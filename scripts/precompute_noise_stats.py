"""Precompute robust per-cube noise normalization statistics once."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.fits_dataset
import src.fits_io


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=[], help="Directory of FITS cubes; repeat as needed.")
    parser.add_argument("--manifest", action="append", default=[], help="CSV manifest; repeat as needed.")
    parser.add_argument("--cube-path-column", default="cube_path")
    parser.add_argument("--output", default="noise_normalization_stats.json")
    return parser.parse_args()


def collect_paths(roots, manifests, cube_path_column):
    paths = []
    for root in roots:
        paths.extend(sorted(Path(root).glob("*.fits")))
    for manifest in manifests:
        with Path(manifest).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                path = Path(row[cube_path_column])
                if not path.is_absolute():
                    path = Path.cwd() / path
                paths.append(path)
    unique = {}
    for path in paths:
        resolved = path.resolve()
        unique[src.fits_dataset.path_key(resolved)] = resolved
    return list(unique.values())


def main():
    args = parse_args()
    paths = collect_paths(args.root, args.manifest, args.cube_path_column)
    if not paths:
        raise ValueError("No FITS paths found; provide --root and/or --manifest")

    cubes = {}
    failures = []
    for index, path in enumerate(paths, start=1):
        try:
            cube = src.fits_io.load_cube(str(path), normalization="none")
            stats = src.fits_dataset.compute_noise_stats(cube)
            stats["shape"] = list(cube.shape)
            cubes[str(path)] = stats
            print(f"[{index}/{len(paths)}] {path.name} sigma={stats['noise_sigma']:.6g} max_snr={stats['max_abs_snr']:.3f}", flush=True)
        except Exception as exc:
            failures.append({"path": str(path), "error": str(exc)})
            print(f"[{index}/{len(paths)}] FAILED {path}: {exc}", flush=True)

    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "median and Gaussian-equivalent MAD (1.4826 * MAD)",
        "cube_count": len(cubes),
        "failure_count": len(failures),
        "cubes": cubes,
        "failures": failures,
    }
    output = Path(args.output)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved {len(cubes)} cube statistics to {output}")
    if failures:
        raise RuntimeError(f"{len(failures)} cubes failed; inspect {output}")


if __name__ == "__main__":
    main()
