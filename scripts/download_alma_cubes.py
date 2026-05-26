"""
Download public ALMA FITS cubes for MAE training.

This script queries ALMA via astroquery, downloads candidate products into a
temporary staging folder, extracts archives, keeps only usable 3D FITS cubes,
then deletes the staging data before moving on to the next target/dataset.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import tarfile
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path

from astropy.io import fits

try:
    from astroquery.alma import Alma
except ImportError as exc:
    raise SystemExit(
        "astroquery is required for ALMA downloads. Install it with:\n"
        "  .\\venv\\Scripts\\python.exe -m pip install astroquery"
    ) from exc


DEFAULT_TARGETS = [
    "M100",
    "NGC 253",
    "Antennae",
    "Orion KL",
    "HL Tau",
    "TW Hya",
    "HD 163296",
    "Lupus",
    "Taurus",
    "Ophiuchus",
]

REJECT_NAME_PARTS = (
    "analysis.log",
    "auxiliary",
    "beam",
    "_bp.",
    "_ph.",
    "calimage",
    "calibrated.log",
    "cont",
    "continuum",
    "dirty",
    ".html",
    "iquv",
    ".mfs.",
    "mask",
    "model",
    "moment",
    ".pdf",
    "pb.",
    "png",
    "pol_cal",
    "polleak",
    "primarybeam",
    "psf",
    "residual",
    "rms",
    "scriptforpi",
    "sigma",
    ".tgz",
    ".txt",
    "weight",
)

PREFER_NAME_PARTS = (
    ".cube",
    ".image",
    ".pbcor",
    "co",
    "line",
)


@dataclass
class KeptCube:
    source_target: str
    source_url: str
    output_path: str
    size_bytes: int
    shape: str


def parse_size(text: str) -> int:
    value = text.strip().lower()
    multipliers = {
        "b": 1,
        "kb": 1024,
        "mb": 1024**2,
        "gb": 1024**3,
    }
    for suffix, multiplier in sorted(multipliers.items(), key=lambda item: len(item[0]), reverse=True):
        if value.endswith(suffix):
            return int(float(value[: -len(suffix)].strip()) * multiplier)
    return int(float(value))


def folder_size(path: Path) -> int:
    return sum(fp.stat().st_size for fp in path.rglob("*") if fp.is_file())


def safe_name(text: str) -> str:
    keep = [ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text]
    return "".join(keep).strip("_") or "alma_cube"


def is_probably_useful_name(path: Path) -> bool:
    name = path.name.lower()
    if not (name.endswith(".fits") or name.endswith(".fits.gz")):
        return False
    if any(part in name for part in REJECT_NAME_PARTS):
        return False
    return any(part in name for part in PREFER_NAME_PARTS)


def likely_spectral_cube_shape(shape: tuple[int, ...], min_channels: int) -> bool:
    return len(shape) == 3 and max(shape) >= min_channels and min(shape) > 4


def fits_shape(path: Path, min_channels: int = 16) -> tuple[int, ...] | None:
    try:
        with fits.open(path, memmap=True) as hdul:
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is None:
                    continue
                shape = tuple(dim for dim in data.shape if dim != 1)
                if likely_spectral_cube_shape(shape, min_channels):
                    return shape
    except Exception:
        return None
    return None


def copy_or_decompress_fits(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.name.lower().endswith(".gz"):
        with gzip.open(src, "rb") as in_f, dst.open("wb") as out_f:
            shutil.copyfileobj(in_f, out_f)
    else:
        shutil.copy2(src, dst)


def extract_archives(staging_dir: Path) -> None:
    for archive in list(staging_dir.rglob("*")):
        if not archive.is_file() or not tarfile.is_tarfile(archive):
            continue
        extract_dir = archive.with_suffix("")
        extract_dir.mkdir(exist_ok=True)
        try:
            with tarfile.open(archive) as tar:
                tar.extractall(extract_dir, filter="data")
        except TypeError:
            with tarfile.open(archive) as tar:
                tar.extractall(extract_dir)


def candidate_urls(alma: Alma, member_uid: str, max_urls_per_dataset: int, max_url_bytes: int) -> list[str]:
    info = alma.get_data_info(member_uid, expand_tarfiles=True)
    urls: list[str] = []

    for row in info:
        row_text = " ".join(str(value).lower() for value in row)
        if ".fits" not in row_text and ".tar" not in row_text:
            continue
        if any(part in row_text for part in REJECT_NAME_PARTS):
            continue
        if "content_length" in info.colnames:
            try:
                content_length = int(row["content_length"])
            except Exception:
                content_length = 0
            if content_length and content_length > max_url_bytes:
                continue

        url = None
        for col in ("access_url", "URL", "url"):
            if col in info.colnames and row[col]:
                url = str(row[col])
                break
        if url is None:
            for value in row:
                text = str(value)
                if text.startswith("http") or text.startswith("https"):
                    url = text
                    break
        if url:
            urls.append(url)

    fits_first = sorted(urls, key=lambda item: (".fits" not in item.lower(), item))
    return fits_first[:max_urls_per_dataset]


def query_member_uids(alma: Alma, target: str, public_only: bool) -> list[str]:
    results = alma.query_object(target, public=public_only, science=True)
    uid_cols = [col for col in ("member_ous_uid", "Member ous id", "obs_id") if col in results.colnames]
    if not uid_cols:
        return []

    values = []
    seen = set()
    for item in results[uid_cols[0]]:
        text = str(item)
        if text and text not in seen:
            values.append(text)
            seen.add(text)
    return values


def keep_valid_fits(
    staging_dir: Path,
    output_dir: Path,
    target: str,
    source_url: str,
    max_cube_bytes: int,
    remaining_bytes: int,
    min_channels: int,
) -> list[KeptCube]:
    kept: list[KeptCube] = []
    candidates = sorted(staging_dir.rglob("*.fits")) + sorted(staging_dir.rglob("*.fits.gz"))

    for candidate in candidates:
        if not is_probably_useful_name(candidate):
            continue

        shape = fits_shape(candidate, min_channels=min_channels)
        if shape is None:
            continue

        size = candidate.stat().st_size
        if size > max_cube_bytes or size > remaining_bytes:
            continue

        name = safe_name(f"{target}_{candidate.name}")
        if name.endswith(".gz"):
            name = name[:-3]
        dst = output_dir / name
        suffix = 1
        while dst.exists():
            dst = output_dir / f"{Path(name).stem}_{suffix}.fits"
            suffix += 1

        copy_or_decompress_fits(candidate, dst)
        kept.append(
            KeptCube(
                source_target=target,
                source_url=source_url,
                output_path=str(dst),
                size_bytes=dst.stat().st_size,
                shape="x".join(str(dim) for dim in shape),
            )
        )
        remaining_bytes -= kept[-1].size_bytes

    return kept


def write_manifest(manifest_path: Path, kept: list[KeptCube]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(item) for item in kept]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else KeptCube.__annotations__.keys())
        writer.writeheader()
        writer.writerows(rows)

    json_path = manifest_path.with_suffix(".json")
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def read_manifest(manifest_path: Path) -> list[KeptCube]:
    if not manifest_path.exists():
        return []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept = []
    for row in rows:
        path = Path(row["output_path"])
        if not path.exists():
            continue
        kept.append(
            KeptCube(
                source_target=row["source_target"],
                source_url=row["source_url"],
                output_path=row["output_path"],
                size_bytes=path.stat().st_size,
                shape=row["shape"],
            )
        )
    return kept


def download_cubes(args: argparse.Namespace) -> list[KeptCube]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)

    max_total_bytes = parse_size(args.max_total_size)
    max_cube_bytes = parse_size(args.max_cube_size)
    kept = read_manifest(manifest_path)
    seen_urls = {item.source_url for item in kept}
    seen_paths = {Path(item.output_path).name for item in kept}

    alma = Alma()
    if args.archive_url:
        alma.archive_url = args.archive_url

    for target in args.targets:
        if len(kept) >= args.max_cubes or folder_size(output_dir) >= max_total_bytes:
            break

        print(f"Querying target: {target}")
        try:
            member_uids = query_member_uids(alma, target, public_only=not args.include_proprietary)
        except Exception as exc:
            print(f"  query failed: {exc}")
            continue

        for member_uid in member_uids[: args.max_datasets_per_target]:
            if len(kept) >= args.max_cubes or folder_size(output_dir) >= max_total_bytes:
                break

            try:
                urls = candidate_urls(alma, member_uid, args.max_urls_per_dataset, max_cube_bytes)
            except Exception as exc:
                print(f"  product lookup failed for {member_uid}: {exc}")
                continue

            for url in urls:
                if url in seen_urls:
                    continue
                if len(kept) >= args.max_cubes or folder_size(output_dir) >= max_total_bytes:
                    break

                remaining = max_total_bytes - folder_size(output_dir)
                if remaining <= 0:
                    break

                print(f"  downloading candidate: {url}")
                if args.dry_run:
                    continue

                with tempfile.TemporaryDirectory(prefix="alma_download_") as tmp:
                    staging_dir = Path(tmp)
                    try:
                        alma.download_files([url], savedir=str(staging_dir), cache=False)
                        extract_archives(staging_dir)
                        new_kept = keep_valid_fits(
                            staging_dir=staging_dir,
                            output_dir=output_dir,
                            target=target,
                            source_url=url,
                            max_cube_bytes=max_cube_bytes,
                            remaining_bytes=remaining,
                            min_channels=args.min_channels,
                        )
                    except Exception as exc:
                        print(f"    failed: {exc}")
                        continue

                if new_kept:
                    new_kept = [item for item in new_kept if Path(item.output_path).name not in seen_paths]
                    kept.extend(new_kept)
                    seen_urls.add(url)
                    seen_paths.update(Path(item.output_path).name for item in new_kept)
                    write_manifest(manifest_path, kept)
                    total_gb = folder_size(output_dir) / 1024**3
                    print(f"    kept {len(new_kept)} cube(s); total kept={len(kept)}, size={total_gb:.2f} GB")

    write_manifest(manifest_path, kept)
    return kept


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and filter ALMA FITS cubes.")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--output-dir", default="Data/alma_cubes")
    parser.add_argument("--manifest", default="Data/alma_cubes_manifest.csv")
    parser.add_argument("--max-total-size", default="1.5GB")
    parser.add_argument("--max-cube-size", default="160MB")
    parser.add_argument("--max-cubes", type=int, default=30)
    parser.add_argument("--min-channels", type=int, default=16)
    parser.add_argument("--max-datasets-per-target", type=int, default=8)
    parser.add_argument("--max-urls-per-dataset", type=int, default=8)
    parser.add_argument("--archive-url", default="https://almascience.eso.org")
    parser.add_argument("--include-proprietary", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    kept = download_cubes(args)
    print(f"Done. Kept {len(kept)} cube(s).")


if __name__ == "__main__":
    main()
