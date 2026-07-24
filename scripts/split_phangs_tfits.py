"""
Split PHANGS ALMA T-FITS cubes into train/eval folders.

By default this keeps 70% of the sorted cubes for training and puts the
remaining cubes in eval. Files are hard-linked when possible, with a copy
fallback for filesystems that do not support links.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path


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


def clean_split_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["split", "source_path", "split_path", "size_bytes"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split phangs_alma_tfits into train/eval FITS folders.")
    parser.add_argument("--source-dir", default="phangs_alma_tfits")
    parser.add_argument("--output-root", default="Data")
    parser.add_argument("--train-dir-name", default="phangs_alma_train")
    parser.add_argument("--eval-dir-name", default="phangs_alma_eval")
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--max-file-size", default="250MB")
    args = parser.parse_args()

    project_root = Path.cwd()
    source_dir = project_root / args.source_dir
    output_root = project_root / args.output_root
    train_dir = output_root / args.train_dir_name
    eval_dir = output_root / args.eval_dir_name

    max_file_size = parse_size(args.max_file_size)
    all_files = sorted(source_dir.glob("*.fits"))
    files = [path for path in all_files if path.stat().st_size <= max_file_size]
    skipped_large = [path for path in all_files if path.stat().st_size > max_file_size]
    if not files:
        raise FileNotFoundError(f"No .fits files within {args.max_file_size} found in {source_dir}")

    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("--train-fraction must be between 0 and 1")

    train_count = int(round(len(files) * args.train_fraction))
    train_files = files[:train_count]
    eval_files = files[train_count:]

    rows: list[dict[str, str]] = []
    for split_name, split_dir, split_files in (
        ("train", train_dir, train_files),
        ("eval", eval_dir, eval_files),
    ):
        clean_split_dir(split_dir)
        for src in split_files:
            dst = split_dir / src.name
            link_or_copy(src, dst)
            rows.append(
                {
                    "split": split_name,
                    "source_path": str(src.relative_to(project_root)),
                    "split_path": str(dst.relative_to(project_root)),
                    "size_bytes": str(src.stat().st_size),
                }
            )

    write_manifest(output_root / "phangs_alma_tfits_split.csv", rows)
    summary = {
        "source_dir": args.source_dir,
        "train_fraction": args.train_fraction,
        "max_file_size": args.max_file_size,
        "train_count": train_count,
        "total_files": len(all_files),
        "eligible_files": len(files),
        "skipped_large_files": len(skipped_large),
        "train_files": len(train_files),
        "eval_files": len(eval_files),
        "train_dir": str(train_dir.relative_to(project_root)),
        "eval_dir": str(eval_dir.relative_to(project_root)),
        "manifest": str((output_root / "phangs_alma_tfits_split.csv").relative_to(project_root)),
    }
    (output_root / "phangs_alma_tfits_split_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
