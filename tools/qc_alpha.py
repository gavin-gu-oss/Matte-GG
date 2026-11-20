#!/usr/bin/env python3
"""Automatic quality control (QC) for (foreground image, alpha matte) pairs.

Checks each image and its matching grayscale alpha matte against configurable
thresholds:
  1. Nearly empty / nearly full alpha check (mean alpha outside [min_mean, max_mean]
     or max < fg_threshold / min > fg_threshold).
  2. Foreground ratio (fraction of pixels with alpha > fg_threshold) within
     [min_fg_ratio, max_fg_ratio] (default: [0.03, 0.97]).
  3. Mid-value ratio (fraction of pixels with mid_low < alpha < mid_high) must
     not be too low (default: < 0.001 indicates hard-cut / near-binary edges).
  4. Edge-band area anomaly: ratio of mid-value pixels to foreground pixels
     must not be too high (default: > 0.6 indicates blurry / collapsed matte).

Outputs a CSV report with columns:
  filename, fg_ratio, mid_ratio, edge_to_fg_ratio, mean_alpha, status, reject_reason
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def find_alpha(alpha_dir: Path, stem: str) -> Path | None:
    png_path = alpha_dir / f"{stem}.png"
    if png_path.is_file():
        return png_path
    for ext in IMAGE_EXTS:
        cand = alpha_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def evaluate_pair(
    img_path: Path,
    alpha_path: Path | None,
    *,
    fg_threshold: float,
    min_fg_ratio: float,
    max_fg_ratio: float,
    mid_low: float,
    mid_high: float,
    min_mid_ratio: float,
    max_edge_fg_ratio: float,
    min_mean_alpha: float,
    max_mean_alpha: float,
    allow_size_mismatch: bool,
) -> dict[str, str]:
    if alpha_path is None:
        return {
            "filename": img_path.name,
            "fg_ratio": "",
            "mid_ratio": "",
            "edge_to_fg_ratio": "",
            "mean_alpha": "",
            "status": "reject",
            "reject_reason": "missing_alpha",
        }

    with Image.open(img_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        img_size = img.size

    with Image.open(alpha_path) as raw_alpha:
        alpha_img = raw_alpha.convert("L")
        alpha_size = alpha_img.size
        alpha = np.asarray(alpha_img, dtype=np.float32) / 255.0

    reasons: list[str] = []

    if img_size != alpha_size and not allow_size_mismatch:
        reasons.append(f"size_mismatch(img={img_size[0]}x{img_size[1]},alpha={alpha_size[0]}x{alpha_size[1]})")

    total_pixels = float(alpha.size)
    mean_alpha = float(alpha.mean())
    max_alpha = float(alpha.max())
    min_alpha = float(alpha.min())

    fg_mask = alpha > fg_threshold
    mid_mask = (alpha > mid_low) & (alpha < mid_high)

    fg_count = int(fg_mask.sum())
    mid_count = int(mid_mask.sum())

    fg_ratio = fg_count / total_pixels
    mid_ratio = mid_count / total_pixels
    edge_to_fg_ratio = (mid_count / float(fg_count)) if fg_count > 0 else float("inf")

    # 1. Nearly empty / nearly full checks
    if mean_alpha < min_mean_alpha or max_alpha <= fg_threshold:
        reasons.append(f"nearly_empty(mean={mean_alpha:.4f},max={max_alpha:.4f})")
    if mean_alpha > max_mean_alpha or min_alpha >= fg_threshold:
        reasons.append(f"nearly_full(mean={mean_alpha:.4f},min={min_alpha:.4f})")

    # 2. Foreground ratio range check
    if fg_ratio < min_fg_ratio:
        reasons.append(f"fg_ratio_low({fg_ratio:.4f}<{min_fg_ratio})")
    elif fg_ratio > max_fg_ratio:
        reasons.append(f"fg_ratio_high({fg_ratio:.4f}>{max_fg_ratio})")

    # 3. Mid-value ratio check (hard-cut / near-binary detection)
    if mid_ratio < min_mid_ratio:
        reasons.append(f"hard_cut_low_mid({mid_ratio:.6f}<{min_mid_ratio})")

    # 4. Edge-band area anomaly check
    if fg_count > 0 and edge_to_fg_ratio > max_edge_fg_ratio:
        reasons.append(f"edge_band_too_large({edge_to_fg_ratio:.4f}>{max_edge_fg_ratio})")

    status = "pass" if not reasons else "reject"
    edge_str = f"{edge_to_fg_ratio:.6f}" if np.isfinite(edge_to_fg_ratio) else "inf"

    return {
        "filename": img_path.name,
        "fg_ratio": f"{fg_ratio:.6f}",
        "mid_ratio": f"{mid_ratio:.6f}",
        "edge_to_fg_ratio": edge_str,
        "mean_alpha": f"{mean_alpha:.6f}",
        "status": status,
        "reject_reason": ";".join(reasons),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automatic quality control for (image, alpha) portrait pairs."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Directory containing foreground images.",
    )
    parser.add_argument(
        "--alpha-dir",
        type=Path,
        required=True,
        help="Directory containing predicted alpha .png mattes.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Output CSV path for the QC report.",
    )
    parser.add_argument(
        "--fg-threshold",
        type=float,
        default=0.5,
        help="Alpha threshold defining foreground pixels (default: 0.5).",
    )
    parser.add_argument(
        "--min-fg-ratio",
        type=float,
        default=0.03,
        help="Minimum allowed foreground area ratio (default: 0.03).",
    )
    parser.add_argument(
        "--max-fg-ratio",
        type=float,
        default=0.97,
        help="Maximum allowed foreground area ratio (default: 0.97).",
    )
    parser.add_argument(
        "--mid-low",
        type=float,
        default=0.05,
        help="Lower bound for intermediate alpha values (default: 0.05).",
    )
    parser.add_argument(
        "--mid-high",
        type=float,
        default=0.95,
        help="Upper bound for intermediate alpha values (default: 0.95).",
    )
    parser.add_argument(
        "--min-mid-ratio",
        type=float,
        default=0.001,
        help="Minimum ratio of mid-value pixels to total pixels (default: 0.001).",
    )
    parser.add_argument(
        "--max-edge-fg-ratio",
        type=float,
        default=0.6,
        help="Maximum ratio of mid-value pixels to foreground pixels (default: 0.6).",
    )
    parser.add_argument(
        "--min-mean-alpha",
        type=float,
        default=0.01,
        help="Minimum mean alpha below which matte is flagged nearly empty (default: 0.01).",
    )
    parser.add_argument(
        "--max-mean-alpha",
        type=float,
        default=0.99,
        help="Maximum mean alpha above which matte is flagged nearly full (default: 0.99).",
    )
    parser.add_argument(
        "--allow-size-mismatch",
        action="store_true",
        help="Do not reject pairs whose image and alpha dimensions differ.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.image_dir.is_dir():
        print(f"ERROR: image directory not found: {args.image_dir}", file=sys.stderr)
        return 1
    if not args.alpha_dir.is_dir():
        print(f"ERROR: alpha directory not found: {args.alpha_dir}", file=sys.stderr)
        return 1

    images = list_images(args.image_dir)
    if not images:
        print(f"ERROR: no images found in {args.image_dir}", file=sys.stderr)
        return 1

    rows: list[dict[str, str]] = []
    reason_counter: Counter[str] = Counter()
    pass_count = 0

    for img_path in images:
        alpha_path = find_alpha(args.alpha_dir, img_path.stem)
        row = evaluate_pair(
            img_path,
            alpha_path,
            fg_threshold=args.fg_threshold,
            min_fg_ratio=args.min_fg_ratio,
            max_fg_ratio=args.max_fg_ratio,
            mid_low=args.mid_low,
            mid_high=args.mid_high,
            min_mid_ratio=args.min_mid_ratio,
            max_edge_fg_ratio=args.max_edge_fg_ratio,
            min_mean_alpha=args.min_mean_alpha,
            max_mean_alpha=args.max_mean_alpha,
            allow_size_mismatch=args.allow_size_mismatch,
        )
        rows.append(row)
        if row["status"] == "pass":
            pass_count += 1
        else:
            for r in row["reject_reason"].split(";"):
                if r:
                    reason_counter[r.split("(")[0]] += 1

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "fg_ratio",
        "mid_ratio",
        "edge_to_fg_ratio",
        "mean_alpha",
        "status",
        "reject_reason",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    reject_count = total - pass_count
    print(
        f"[qc_alpha] total={total} pass={pass_count} reject={reject_count} "
        f"pass_rate={pass_count / total * 100:.1f}% -> {args.output_csv}",
        flush=True,
    )
    if reason_counter:
        summary = ", ".join(f"{k}={v}" for k, v in reason_counter.most_common())
        print(f"[qc_alpha] reject reasons: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
