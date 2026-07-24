"""
Download paired PHANGS-ALMA CO(2-1) products.

The downloader looks for public PHANGS-style ALMA products, keeps moment-0
FITS maps in one folder, and saves the corresponding CO(2-1) cube FITS in a
second folder. A pair is kept only when both files are found from the same
PHANGS product listing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request
from urllib.request import urlopen

from astropy.io import fits

PHANGS_GROUP_INDEX_URL = "https://almascience.nrao.edu/almadata/lp/PHANGS/phangs_groups/"
HTTP_USER_AGENT = "radio-cube-project/1.0"
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}
DOWNLOAD_CHUNK_SIZE = 1024 * 1024


DEFAULT_TARGETS = [
    "NGC 4321",
    "NGC 628",
    "NGC 1566",
    "NGC 3627",
    "NGC 1300",
    "NGC 1087",
    "NGC 4254",
    "NGC 4303",
    "NGC 4535",
    "NGC 5068",
    "NGC 3351",
    "NGC 2835",
    "NGC 1512",
    "NGC 1672",
    "NGC 1365",
    "NGC 7496",
    "IC 5332",
]

TARGET_ALIASES = {
    "m100": "ngc4321",
    "messier100": "ngc4321",
}

CO21_TOKENS = (
    "co21",
    "co_2-1",
    "co_2_1",
    "12co21",
    "12co_2-1",
    "12co_2_1",
    "12co2-1",
    "12co2_1",
    "12co(2-1)",
)

ISOTOPOLOGUE_TOKENS = (
    "13co",
    "c18o",
    "18co",
    "c17o",
)

MOM0_TOKENS = (
    "mom0",
    "moment0",
    "moment_0",
    "mom_0",
)

REJECT_PRODUCT_TOKENS = (
    "analysis.log",
    "auxiliary",
    "calibrated.log",
    "continuum",
    "dirty",
    ".html",
    "mask",
    "model",
    "mom1",
    "mom2",
    "moment1",
    "moment2",
    "noise",
    "primarybeam",
    "psf",
    "residual",
    "rms",
    "scriptforpi",
    "sigma",
    ".txt",
    "weight",
)


@dataclass
class KeptPair:
    source_target: str
    source_url: str
    mom0_path: str
    cube_path: str
    mom0_size_bytes: int
    cube_size_bytes: int
    mom0_shape: str
    cube_shape: str
    mom0_sha256: str
    cube_sha256: str
    pair_key: str


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.links.append(value)


def parse_size(text: str) -> int:
    value = text.strip().lower()
    multipliers = {
        "b": 1,
        "kb": 1024,
        "kib": 1024,
        "mb": 1024**2,
        "mib": 1024**2,
        "gb": 1024**3,
        "gib": 1024**3,
        "tb": 1024**4,
        "tib": 1024**4,
    }
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([kmgt]?i?b)?", value)
    if not match:
        raise argparse.ArgumentTypeError(f"Invalid size {text!r}; use values such as 250MB, 1.5GiB, or 40GB")

    number = float(match.group(1))
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"Size must be finite and greater than zero, got {text!r}")
    suffix = match.group(2) or "b"
    size = int(number * multipliers[suffix])
    if size <= 0:
        raise argparse.ArgumentTypeError(f"Size rounds to zero bytes: {text!r}")
    return size


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {text!r}")
    return value


def folder_size(path: Path) -> int:
    return sum(fp.stat().st_size for fp in path.rglob("*") if fp.is_file())


def _retry_delay(attempt: int) -> float:
    return min(2 ** attempt, 30)


def _request(
    url: str,
    *,
    method: str = "GET",
    timeout: int = 60,
    headers: dict[str, str] | None = None,
    attempts: int = 4,
):
    request_headers = {"User-Agent": HTTP_USER_AGENT, "Accept": "*/*"}
    if headers:
        request_headers.update(headers)

    last_error: Exception | None = None
    for attempt in range(attempts):
        request = Request(url, method=method, headers=request_headers)
        try:
            return urlopen(request, timeout=timeout)
        except HTTPError as exc:
            last_error = exc
            if exc.code not in RETRYABLE_HTTP_STATUS:
                raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}") from exc
            exc.close()
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc

        if attempt + 1 < attempts:
            time.sleep(_retry_delay(attempt))

    raise RuntimeError(f"{method} {url} failed after {attempts} attempts: {last_error}") from last_error


def read_url_text(url: str, timeout: int = 60) -> str:
    with _request(url, timeout=timeout) as response:
        payload = response.read()
        charset = response.headers.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def url_content_length(url: str, timeout: int = 30) -> int | None:
    try:
        with _request(url, method="HEAD", timeout=timeout) as response:
            value = response.headers.get("Content-Length")
    except Exception:
        value = None

    if value:
        try:
            return int(value)
        except ValueError:
            pass

    # Some archive servers reject HEAD. A one-byte range request can still
    # reveal the total size without downloading the product.
    try:
        with _request(url, timeout=timeout, headers={"Range": "bytes=0-0"}) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.search(r"/(\d+)$", content_range)
            if match:
                return int(match.group(1))
    except Exception:
        pass
    return None


def index_links(url: str) -> list[str]:
    parser = LinkParser()
    parser.feed(read_url_text(url))
    return [urljoin(url, link) for link in parser.links if link not in ("../", "/")]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(text: str) -> str:
    keep = [ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text]
    return "".join(keep).strip("_") or "phangs_alma"


def canonical_target_name(text: str) -> str:
    compact = re.sub(r"[^a-z0-9]+", "", text.lower())
    compact = TARGET_ALIASES.get(compact, compact)
    match = re.fullmatch(r"(ngc|ic)0*(\d+)", compact)
    if match:
        return f"{match.group(1)}{int(match.group(2))}"
    return compact


def canonical_targets(targets: list[str]) -> list[str]:
    canonical = []
    seen = set()
    for target in targets:
        name = canonical_target_name(target)
        if name and name not in seen:
            canonical.append(name)
            seen.add(name)
    return canonical


def target_from_product_key(key: str) -> str:
    match = re.search(r"(?:ngc|ic)[_\s-]*0*\d+|m100|messier[\s_-]*100", key.lower())
    return canonical_target_name(match.group(0)) if match else ""


def clean_fits_name(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".fits.gz"):
        return name[:-3]
    return name


def url_name(url: str) -> str:
    return Path(urlparse(url).path).name


def has_any(text: str, tokens: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in tokens)


def is_phangs_text(text: str) -> bool:
    lowered = text.lower()
    return "phangs" in lowered or "ngc" in lowered or "ic_" in lowered or "m100" in lowered


def is_co21_text(text: str) -> bool:
    lowered = text.lower()
    if has_any(lowered, ISOTOPOLOGUE_TOKENS):
        return False
    if has_any(lowered, CO21_TOKENS):
        return True
    return bool(re.search(r"(?<![a-z0-9])co[\W_]*2[\W_]*1(?![a-z0-9])", lowered))


def is_mom0_name(name: str) -> bool:
    lowered = name.lower()
    if lowered.endswith(".fits.gz"):
        lowered = lowered[:-3]
    if not (lowered.endswith(".fits") and is_phangs_text(lowered) and is_co21_text(lowered)):
        return False
    if has_any(lowered, REJECT_PRODUCT_TOKENS):
        return False
    return has_any(lowered, MOM0_TOKENS)


def is_cube_name(name: str) -> bool:
    lowered = name.lower()
    if lowered.endswith(".fits.gz"):
        lowered = lowered[:-3]
    if not (lowered.endswith(".fits") and is_phangs_text(lowered) and is_co21_text(lowered)):
        return False
    if has_any(lowered, REJECT_PRODUCT_TOKENS + MOM0_TOKENS):
        return False
    return ".cube" in lowered or lowered.endswith("co21.fits") or "_co21_" in lowered or "_co21." in lowered


def pair_key(path: Path) -> str:
    name = clean_fits_name(path)
    name = re.sub(r"\.fits$", "", name)
    name = re.sub(r"(^|[_\-.])(broad|strict|mom0|moment0|moment_0|mom_0)(?=$|[_\-.])", "_", name)
    name = re.sub(r"(^|[_\-.])(cube|image|pbcor|pbcorr|native|round)(?=$|[_\-.])", "_", name)
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    match = re.search(r"((?:ngc|ic)_?\d+|m100).*?(co21|co_2_1|co2_1)", name)
    if match:
        return match.group(0)
    return name


def pair_key_from_name(name: str) -> str:
    return pair_key(Path(name))


def validate_fits_product(path: Path, kind: str) -> str:
    if kind not in {"mom0", "cube"}:
        raise ValueError(f"Unknown FITS product kind: {kind}")

    file_size = path.stat().st_size
    selected_shape: tuple[int, ...] | None = None
    selected_header = None
    try:
        with fits.open(path, mode="readonly", memmap=True, do_not_scale_image_data=True) as hdul:
            hdul.verify("exception")
            for hdu in hdul:
                info = hdu.fileinfo()
                if info:
                    expected_end = int(info.get("datLoc", 0)) + int(info.get("datSpan", 0))
                    if expected_end > file_size:
                        raise ValueError(
                            f"truncated FITS HDU: needs at least {expected_end} bytes, file has {file_size}"
                        )

                shape = tuple(int(dim) for dim in getattr(hdu, "shape", ()) if dim != 1)
                if shape:
                    selected_shape = shape
                    selected_header = hdu.header
                    break
    except Exception as exc:
        raise ValueError(f"Invalid {kind} FITS file {path.name}: {exc}") from exc

    expected_dims = 2 if kind == "mom0" else 3
    if selected_shape is None or len(selected_shape) != expected_dims:
        raise ValueError(
            f"{kind} FITS {path.name} must have {expected_dims} non-singleton dimensions, "
            f"got {selected_shape}"
        )

    if kind == "cube":
        ctype_values = [
            str(selected_header.get(f"CTYPE{axis}", "")).upper()
            for axis in range(1, int(selected_header.get("NAXIS", 0)) + 1)
        ]
        spectral_tokens = ("FREQ", "VELO", "VRAD", "VOPT", "WAVE")
        if not any(any(token in ctype for token in spectral_tokens) for ctype in ctype_values):
            raise ValueError(f"cube FITS {path.name} has no identifiable spectral CTYPE axis")

    return "x".join(str(dim) for dim in selected_shape)


def unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    suffix = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{suffix}{path.suffix}")
        if not candidate.exists():
            return candidate
        suffix += 1


def _expected_download_size(response, start_byte: int) -> int | None:
    content_range = response.headers.get("Content-Range", "")
    match = re.search(r"/(\d+)$", content_range)
    if match:
        return int(match.group(1))

    content_length = response.headers.get("Content-Length")
    if content_length:
        try:
            return start_byte + int(content_length)
        except ValueError:
            pass
    return None


def download_file(url: str, dst: Path, timeout: int = 120, attempts: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + ".part")
    last_error: Exception | None = None

    for attempt in range(attempts):
        start_byte = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={start_byte}-"} if start_byte else {}
        try:
            with _request(url, timeout=timeout, headers=headers) as response:
                status = getattr(response, "status", response.getcode())
                if start_byte and status != 206:
                    # The server ignored Range, so restart instead of appending
                    # a second full response to the partial file.
                    start_byte = 0
                    mode = "wb"
                else:
                    mode = "ab" if start_byte else "wb"

                expected_size = _expected_download_size(response, start_byte)
                with partial.open(mode) as output:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        output.write(chunk)

            actual_size = partial.stat().st_size
            if expected_size is not None and actual_size != expected_size:
                raise IOError(f"incomplete response: expected {expected_size} bytes, received {actual_size}")

            os.replace(partial, dst)
            return
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt))

    raise RuntimeError(f"Download failed after {attempts} attempts: {url}: {last_error}") from last_error


def group_product_pairs(group_url: str) -> list[tuple[str, str, str]]:
    links = index_links(group_url)
    mom0_by_key: dict[str, list[str]] = {}
    cube_by_key: dict[str, list[str]] = {}
    for link in links:
        name = url_name(link)
        if is_mom0_name(name):
            mom0_by_key.setdefault(pair_key_from_name(name), []).append(link)
        elif is_cube_name(name):
            cube_by_key.setdefault(pair_key_from_name(name), []).append(link)

    pairs = []
    for key, mom0_links in mom0_by_key.items():
        cube_links = cube_by_key.get(key)
        if not cube_links:
            continue
        mom0_links = sorted(mom0_links, key=lambda url: ("broad_mom0" not in url_name(url).lower(), url_name(url)))
        cube_links = sorted(cube_links, key=lambda url: ("pbcor" not in url_name(url).lower(), url_name(url)))
        pairs.append((key, mom0_links[0], cube_links[0]))
    return pairs


def write_manifest(manifest_path: Path, kept: list[KeptPair]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(item) for item in kept]
    fieldnames = list(KeptPair.__annotations__.keys())
    csv_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(csv_tmp, manifest_path)

    json_path = manifest_path.with_suffix(".json")
    json_tmp = json_path.with_name(json_path.name + ".tmp")
    with json_tmp.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(json_tmp, json_path)


def read_manifest(manifest_path: Path) -> list[KeptPair]:
    if not manifest_path.exists():
        return []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        KeptPair(
            source_target=row["source_target"],
            source_url=row["source_url"],
            mom0_path=row["mom0_path"],
            cube_path=row["cube_path"],
            mom0_size_bytes=int(row.get("mom0_size_bytes") or 0),
            cube_size_bytes=int(row.get("cube_size_bytes") or 0),
            mom0_shape=row.get("mom0_shape", ""),
            cube_shape=row.get("cube_shape", ""),
            mom0_sha256=row.get("mom0_sha256", ""),
            cube_sha256=row.get("cube_sha256", ""),
            pair_key=row.get("pair_key", ""),
        )
        for row in rows
        if Path(row["mom0_path"]).exists() and Path(row["cube_path"]).exists()
    ]


def keep_url_pair(
    mom0_url: str,
    cube_url: str,
    mom0_dir: Path,
    cube_dir: Path,
    source_target: str,
    seen_hashes: set[str],
    pair_key_value: str,
    max_cube_bytes: int,
    remaining_bytes: int,
) -> KeptPair | None:
    with tempfile.TemporaryDirectory(prefix="phangs_pair_download_") as tmp:
        tmp = Path(tmp)
        mom0_tmp = tmp / "mom0.fits"
        cube_tmp = tmp / "cube.fits"
        download_file(mom0_url, mom0_tmp)
        download_file(cube_url, cube_tmp)

        mom0_size = mom0_tmp.stat().st_size
        cube_size = cube_tmp.stat().st_size
        if cube_size > max_cube_bytes:
            raise ValueError(f"cube is {cube_size} bytes, exceeding the {max_cube_bytes}-byte limit")
        if mom0_size + cube_size > remaining_bytes:
            raise ValueError(
                f"pair needs {mom0_size + cube_size} bytes but only {remaining_bytes} bytes remain"
            )

        mom0_shape = validate_fits_product(mom0_tmp, "mom0")
        cube_shape = validate_fits_product(cube_tmp, "cube")
        mom0_sha = file_sha256(mom0_tmp)
        cube_sha = file_sha256(cube_tmp)
        if mom0_sha in seen_hashes or cube_sha in seen_hashes:
            return None

        mom0_dst = unique_destination(mom0_dir / safe_name(url_name(mom0_url)))
        cube_dst = unique_destination(cube_dir / safe_name(url_name(cube_url)))
        moved: list[Path] = []
        try:
            shutil.move(str(mom0_tmp), mom0_dst)
            moved.append(mom0_dst)
            shutil.move(str(cube_tmp), cube_dst)
            moved.append(cube_dst)
        except Exception:
            for path in moved:
                path.unlink(missing_ok=True)
            raise

    seen_hashes.add(mom0_sha)
    seen_hashes.add(cube_sha)
    return KeptPair(
        source_target=source_target,
        source_url=f"{mom0_url} | {cube_url}",
        mom0_path=str(mom0_dst),
        cube_path=str(cube_dst),
        mom0_size_bytes=mom0_size,
        cube_size_bytes=cube_size,
        mom0_shape=mom0_shape,
        cube_shape=cube_shape,
        mom0_sha256=mom0_sha,
        cube_sha256=cube_sha,
        pair_key=pair_key_value,
    )


def download_pairs(args: argparse.Namespace) -> list[KeptPair]:
    mom0_dir = Path(args.mom0_dir)
    cube_dir = Path(args.cube_dir)
    manifest_path = Path(args.manifest)
    mom0_dir.mkdir(parents=True, exist_ok=True)
    cube_dir.mkdir(parents=True, exist_ok=True)

    kept = read_manifest(manifest_path)
    planned_count = 0
    seen_hashes = {item.mom0_sha256 for item in kept} | {item.cube_sha256 for item in kept}
    seen_pair_keys = {item.pair_key for item in kept} | set(args.skip_pair_keys)
    max_total_bytes = (
        args.max_total_size if isinstance(args.max_total_size, int) else parse_size(args.max_total_size)
    )
    max_cube_bytes = (
        args.max_cube_size if isinstance(args.max_cube_size, int) else parse_size(args.max_cube_size)
    )
    selected_targets = set(canonical_targets(args.targets))
    if not selected_targets:
        raise ValueError("At least one target is required")
    stored_bytes = folder_size(mom0_dir) + folder_size(cube_dir)

    group_urls = [url for url in index_links(args.group_index_url) if url.rstrip("/").split("/")[-1].startswith("group.uid")]
    print(
        f"Scanning {len(group_urls)} PHANGS group page(s) for "
        f"{len(selected_targets)} canonical target(s); keeping up to {args.max_pairs} pair(s).",
        flush=True,
    )
    for group_idx, group_url in enumerate(group_urls, start=1):
        if len(kept) + planned_count >= args.max_pairs:
            break
        if stored_bytes >= max_total_bytes:
            break

        print(f"[{group_idx}/{len(group_urls)}] {group_url}", flush=True)
        try:
            pairs = group_product_pairs(group_url)
        except Exception as exc:
            print(f"Skipping {group_url}: {exc}", flush=True)
            continue

        for key, mom0_url, cube_url in pairs:
            if len(kept) + planned_count >= args.max_pairs:
                break
            if key in seen_pair_keys:
                continue
            source_target = target_from_product_key(key)
            if source_target not in selected_targets:
                continue
            cube_size = url_content_length(cube_url)
            if cube_size is not None and cube_size > max_cube_bytes:
                print(
                    f"Skipping {key}: cube size {cube_size / 1024**2:.1f} MiB exceeds "
                    f"{max_cube_bytes / 1024**2:.1f} MiB",
                    flush=True,
                )
                seen_pair_keys.add(key)
                continue
            print(f"Downloading pair {key}:", flush=True)
            print(f"  mom0: {url_name(mom0_url)}", flush=True)
            print(f"  cube: {url_name(cube_url)}", flush=True)
            if args.dry_run:
                planned_count += 1
                seen_pair_keys.add(key)
                continue
            try:
                pair = keep_url_pair(
                    mom0_url=mom0_url,
                    cube_url=cube_url,
                    mom0_dir=mom0_dir,
                    cube_dir=cube_dir,
                    source_target=source_target,
                    seen_hashes=seen_hashes,
                    pair_key_value=key,
                    max_cube_bytes=max_cube_bytes,
                    remaining_bytes=max_total_bytes - stored_bytes,
                )
            except Exception as exc:
                print(f"  failed: {exc}", flush=True)
                continue

            if pair is not None:
                kept.append(pair)
                seen_pair_keys.add(pair.pair_key)
                stored_bytes += pair.mom0_size_bytes + pair.cube_size_bytes
                write_manifest(manifest_path, kept)
                print(f"  kept pair; total kept={len(kept)}", flush=True)

    if not args.dry_run:
        write_manifest(manifest_path, kept)
    else:
        print(f"Dry run complete: {planned_count} new pair(s) would be downloaded.", flush=True)
    return kept


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download paired PHANGS-ALMA CO(2-1) mom0 maps and cubes.")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--mom0-dir", default="phangs_alma_mom0")
    parser.add_argument("--cube-dir", default="phangs_alma_tfits")
    parser.add_argument("--manifest", default="phangs_alma_pairs_manifest.csv")
    parser.add_argument("--max-pairs", "--max-cubes", dest="max_pairs", type=positive_int, default=10)
    parser.add_argument("--max-total-size", type=parse_size, default=parse_size("40GB"))
    parser.add_argument("--max-cube-size", type=parse_size, default=parse_size("250MB"))
    parser.add_argument("--group-index-url", default=PHANGS_GROUP_INDEX_URL)
    parser.add_argument("--skip-pair-keys", nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    kept = download_pairs(args)
    print(f"Done. Kept {len(kept)} paired PHANGS-ALMA product(s).")


if __name__ == "__main__":
    main()
