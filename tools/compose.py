#!/usr/bin/env python3
"""Portrait matting composition and augmentation pipeline for Matte-GG D1.

Features:
  - Source-grouped train/val split (default 5% sources -> val, rest -> train),
    guaranteeing no source/person crosses between train and val. Writes
    `split.csv` (filename, source_key, split).
  - Composites each foreground + alpha onto random backgrounds N times
    (default N=10) with reproducible seeding (default seed=42).
  - Synchronized geometric transforms (scale 0.6-1.4, rotate +-10 deg) applied
    identically to both foreground RGB and ground-truth alpha.
  - Full augmentation suite (each randomly triggered):
      1. Scale 0.6-1.4 (sync fg + alpha)
      2. Rotation +-10 deg (sync fg + alpha)
      3. Color temperature jitter
      4. Brightness jitter
      5. Backlight simulation (brighten background + darken foreground)
      6. Side-light shadow (smooth directional gradient darkening)
      7. Beauty smoothing (subtle foreground-only smoothing filter)
      8. Gaussian blur
      9. Motion blur
     10. Phone sensor noise (Gaussian noise)
     11. JPEG compression quality 40-95 (with optional double compression)
  - Outputs `<fg_stem>__<idx:03d>.jpg` under `images/` and matching
    `<fg_stem>__<idx:03d>.png` under `alphas/`, plus `compose_log.csv`.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import random
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir()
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


def load_qc_pass_set(qc_csv: Path) -> set[str]:
    passed: set[str] = set()
    with qc_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status", "").strip().lower() == "pass":
                passed.add(row["filename"].strip())
    return passed


def extract_source_key(filename: str, rule: str) -> str:
    """Extract source/person grouping key from filename according to rule.

    Supported rules:
      - 'prefix' (default): first token split by '_' (or '-' if '_' absent)
      - 'stem': entire filename stem
      - 'delim:<sep>:<count>': join first <count> tokens split by <sep>
      - 'regex:<pattern>': first capturing group (or full match) on stem
    """
    stem = Path(filename).stem
    if rule == "prefix":
        if "_" in stem:
            return stem.split("_", 1)[0]
        if "-" in stem:
            return stem.split("-", 1)[0]
        return stem
    if rule == "stem":
        return stem
    if rule.startswith("delim:"):
        parts = rule.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid delim rule (expected delim:<sep>:<count>): {rule}")
        sep, count_s = parts[1], parts[2]
        count = int(count_s)
        tokens = stem.split(sep)
        return sep.join(tokens[:count])
    if rule.startswith("regex:"):
        pattern = rule[len("regex:"):]
        m = re.search(pattern, stem)
        if not m:
            return stem
        return m.group(1) if m.groups() else m.group(0)
    raise ValueError(f"Unsupported --source-key rule: {rule}")


def split_by_source(
    fg_paths: Sequence[Path],
    source_rule: str,
    val_ratio: float,
    seed: int,
) -> tuple[dict[str, str], dict[str, str]]:
    """Assign each foreground file to 'train' or 'val' grouped by source key."""
    file_to_source: dict[str, str] = {}
    unique_sources_set: set[str] = set()
    for p in fg_paths:
        key = extract_source_key(p.name, source_rule)
        file_to_source[p.name] = key
        unique_sources_set.add(key)

    unique_sources = sorted(unique_sources_set)
    rng = random.Random(seed)
    rng.shuffle(unique_sources)

    n_sources = len(unique_sources)
    if val_ratio <= 0.0 or n_sources < 2:
        n_val = 0
    else:
        n_val = max(1, int(round(n_sources * val_ratio)))
        n_val = min(n_val, n_sources - 1)

    val_sources = set(unique_sources[:n_val])
    file_to_split = {
        fname: ("val" if src in val_sources else "train")
        for fname, src in file_to_source.items()
    }

    # Verify zero leakage between splits
    train_src = {file_to_source[fn] for fn, sp in file_to_split.items() if sp == "train"}
    val_src = {file_to_source[fn] for fn, sp in file_to_split.items() if sp == "val"}
    assert train_src.isdisjoint(val_src), "Source leakage detected between train and val!"

    return file_to_split, file_to_source


def cover_resize_bg(bg_img: Image.Image, target_w: int, target_h: int, rng: random.Random) -> Image.Image:
    """Aspect-ratio-preserving cover resize + random crop to (target_w, target_h)."""
    bw, bh = bg_img.size
    scale = max(target_w / float(bw), target_h / float(bh))
    new_w = max(target_w, int(math.ceil(bw * scale)))
    new_h = max(target_h, int(math.ceil(bh * scale)))
    resized = bg_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    max_x = new_w - target_w
    max_y = new_h - target_h
    x0 = rng.randint(0, max_x) if max_x > 0 else 0
    y0 = rng.randint(0, max_y) if max_y > 0 else 0
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def apply_geometric_sync(
    fg_rgb: Image.Image,
    alpha_f: Image.Image,
    out_w: int,
    out_h: int,
    scale: float,
    angle_deg: float,
    rng: random.Random,
) -> tuple[Image.Image, Image.Image]:
    """Apply identical scale + translation + rotation to foreground RGB and alpha."""
    # Scale around target dimensions
    scaled_w = max(16, int(round(out_w * scale)))
    scaled_h = max(16, int(round(out_h * scale)))

    fg_s = fg_rgb.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
    al_s = alpha_f.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)

    # Place on canvas of size (out_w, out_h).
    # For scale < 1.0, keep bottom anchored near bottom edge so half-body portraits
    # do not float unnaturally, with small random horizontal jitter.
    fg_canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))
    al_canvas = Image.new("F", (out_w, out_h), 0.0)

    if scaled_w <= out_w:
        max_dx = out_w - scaled_w
        dx = rng.randint(0, max_dx) if max_dx > 0 else 0
    else:
        excess_x = scaled_w - out_w
        dx = -rng.randint(0, excess_x)

    if scaled_h <= out_h:
        # Anchor near bottom with slight upward jitter (up to 15% of spare height)
        spare_y = out_h - scaled_h
        up_jitter = rng.randint(0, max(0, int(round(spare_y * 0.15))))
        dy = spare_y - up_jitter
    else:
        excess_y = scaled_h - out_h
        # Keep upper head region visible (bias crop toward top)
        dy = -rng.randint(0, max(0, int(round(excess_y * 0.4))))

    fg_canvas.paste(fg_s, (dx, dy))
    al_canvas.paste(al_s, (dx, dy))

    if abs(angle_deg) > 1e-4:
        fg_canvas = fg_canvas.rotate(
            angle_deg,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=(0, 0, 0),
        )
        al_canvas = al_canvas.rotate(
            angle_deg,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=0.0,
        )

    return fg_canvas, al_canvas


def apply_beauty_smooth(fg_arr: np.ndarray, radius: float, strength: float) -> np.ndarray:
    """Subtle edge-preserving-like beauty smoothing applied only to foreground RGB."""
    fg_u8 = np.clip(np.round(fg_arr), 0, 255).astype(np.uint8)
    blurred = np.asarray(
        Image.fromarray(fg_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radius)),
        dtype=np.float32,
    )
    # Preserve strong edges by attenuating blend weight where local diff is high
    diff = np.abs(fg_arr - blurred).mean(axis=2, keepdims=True)
    edge_weight = np.exp(-((diff / 18.0) ** 2))
    blend = strength * edge_weight
    return fg_arr * (1.0 - blend) + blurred * blend


def apply_color_temp(arr: np.ndarray, temp_shift: float) -> np.ndarray:
    """Shift color temperature: positive -> warmer (+R/-B), negative -> cooler (-R/+B)."""
    gains = np.array(
        [1.0 + temp_shift, 1.0 + 0.15 * temp_shift, 1.0 - temp_shift],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    return np.clip(arr * gains, 0.0, 255.0)


def apply_brightness(arr: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(arr * factor, 0.0, 255.0)


def apply_side_shadow(
    arr: np.ndarray,
    side: str,
    dark_factor: float,
    tilt: float,
) -> np.ndarray:
    """Apply smooth directional gradient darkening from left or right side."""
    h, w, _ = arr.shape
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
    coord = xs + tilt * ys
    coord = np.clip(coord, 0.0, 1.0)
    if side == "right":
        coord = 1.0 - coord
    # Smoothstep curve so transition looks like natural directional side lighting
    smooth = coord * coord * (3.0 - 2.0 * coord)
    mask = dark_factor + (1.0 - dark_factor) * smooth
    return np.clip(arr * mask[:, :, None], 0.0, 255.0)


def apply_gaussian_blur(arr: np.ndarray, radius: float) -> np.ndarray:
    img_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    out = Image.fromarray(img_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(out, dtype=np.float32)


def make_motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    """Create normalized 2D linear motion blur kernel of odd size."""
    kernel = np.zeros((size, size), dtype=np.float32)
    center = (size - 1) / 2.0
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    n_samples = size * 4
    for t in np.linspace(-center, center, n_samples):
        x = int(round(center + t * cos_a))
        y = int(round(center + t * sin_a))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] += 1.0
    total = kernel.sum()
    if total <= 0:
        kernel[size // 2, size // 2] = 1.0
    else:
        kernel /= total
    return kernel


def apply_motion_blur(arr: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    kernel = make_motion_kernel(ksize, angle_deg)
    pad = ksize // 2
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w, _ = arr.shape
    out = np.zeros_like(arr, dtype=np.float32)
    nz_y, nz_x = np.nonzero(kernel)
    for ky, kx in zip(nz_y, nz_x):
        weight = float(kernel[ky, kx])
        out += weight * padded[ky : ky + h, kx : kx + w, :]
    return np.clip(out, 0.0, 255.0)


def apply_phone_noise(arr: np.ndarray, sigma: float, np_rng: np.random.Generator) -> np.ndarray:
    noise = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 255.0)


def apply_jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as reloaded:
        return reloaded.convert("RGB").copy()


def compose_one(
    fg_rgb: Image.Image,
    alpha_f: Image.Image,
    bg_rgb: Image.Image,
    sample_seed: int,
    out_size: tuple[int, int] | None,
) -> tuple[Image.Image, Image.Image, int, str]:
    """Generate one augmented composite image and synchronized ground-truth alpha."""
    rng = random.Random(sample_seed)
    np_rng = np.random.default_rng(sample_seed)

    target_w, target_h = out_size if out_size is not None else fg_rgb.size
    aug_tags: list[str] = []

    # 1. Scale (0.6 - 1.4)
    if rng.random() < 0.75:
        scale = rng.uniform(0.6, 1.4)
        aug_tags.append(f"scale={scale:.2f}")
    else:
        scale = 1.0

    # 2. Rotation (+-10 deg)
    if rng.random() < 0.65:
        angle = rng.uniform(-10.0, 10.0)
        aug_tags.append(f"rot={angle:+.1f}")
    else:
        angle = 0.0

    fg_geo, alpha_geo = apply_geometric_sync(
        fg_rgb, alpha_f, target_w, target_h, scale, angle, rng
    )
    bg_crop = cover_resize_bg(bg_rgb, target_w, target_h, rng)

    fg_arr = np.asarray(fg_geo, dtype=np.float32)
    bg_arr = np.asarray(bg_crop, dtype=np.float32)
    alpha_arr = np.clip(np.asarray(alpha_geo, dtype=np.float32), 0.0, 1.0)

    # 3. Beauty smoothing (foreground only)
    if rng.random() < 0.40:
        radius = rng.uniform(0.8, 1.6)
        strength = rng.uniform(0.25, 0.55)
        fg_arr = apply_beauty_smooth(fg_arr, radius=radius, strength=strength)
        aug_tags.append(f"beauty(r={radius:.1f},s={strength:.2f})")

    # 4. Backlight simulation (brighten background + darken foreground)
    if rng.random() < 0.35:
        bg_boost = rng.uniform(1.18, 1.45)
        bg_lift = rng.uniform(8.0, 24.0)
        fg_dim = rng.uniform(0.65, 0.85)
        bg_arr = np.clip(bg_arr * bg_boost + bg_lift, 0.0, 255.0)
        fg_arr = np.clip(fg_arr * fg_dim, 0.0, 255.0)
        aug_tags.append(f"backlight(bg={bg_boost:.2f},fg={fg_dim:.2f})")

    # 5. Side-light shadow (one-side gradient darkening)
    if rng.random() < 0.35:
        side = rng.choice(["left", "right"])
        dark_factor = rng.uniform(0.45, 0.78)
        tilt = rng.uniform(-0.25, 0.25)
        fg_arr = apply_side_shadow(fg_arr, side=side, dark_factor=dark_factor, tilt=tilt)
        aug_tags.append(f"side_shadow({side},{dark_factor:.2f})")

    # 6. Color temperature jitter
    if rng.random() < 0.60:
        temp_shift = rng.uniform(-0.14, 0.14)
        fg_arr = apply_color_temp(fg_arr, temp_shift)
        # Apply matching or slightly shifted temperature to background
        bg_shift = temp_shift * rng.uniform(0.5, 1.1)
        bg_arr = apply_color_temp(bg_arr, bg_shift)
        aug_tags.append(f"temp={temp_shift:+.2f}")

    # 7. Brightness jitter
    if rng.random() < 0.60:
        bright = rng.uniform(0.78, 1.24)
        fg_arr = apply_brightness(fg_arr, bright)
        bg_arr = apply_brightness(bg_arr, bright * rng.uniform(0.92, 1.08))
        aug_tags.append(f"bright={bright:.2f}")

    # Alpha compositing
    a3 = alpha_arr[:, :, None]
    comp = fg_arr * a3 + bg_arr * (1.0 - a3)
    comp = np.clip(comp, 0.0, 255.0)

    # 8. Gaussian blur or 9. Motion blur (allow either or both with modest prob)
    if rng.random() < 0.30:
        g_radius = rng.uniform(0.5, 1.6)
        comp = apply_gaussian_blur(comp, radius=g_radius)
        aug_tags.append(f"gblur={g_radius:.2f}")

    if rng.random() < 0.25:
        ksize = rng.choice([3, 5, 7, 9])
        m_angle = rng.uniform(0.0, 180.0)
        comp = apply_motion_blur(comp, ksize=ksize, angle_deg=m_angle)
        aug_tags.append(f"mblur(k={ksize},a={m_angle:.0f})")

    # 10. Phone noise (Gaussian noise)
    if rng.random() < 0.45:
        sigma = rng.uniform(2.0, 10.0)
        comp = apply_phone_noise(comp, sigma=sigma, np_rng=np_rng)
        aug_tags.append(f"noise={sigma:.1f}")

    comp_img = Image.fromarray(np.clip(np.round(comp), 0, 255).astype(np.uint8), mode="RGB")

    # 11. JPEG compression q40-95 (optional double encode + save quality)
    jpeg_q = rng.randint(40, 95)
    if rng.random() < 0.30:
        q1 = rng.randint(40, 85)
        comp_img = apply_jpeg_roundtrip(comp_img, quality=q1)
        aug_tags.append(f"jpeg_reenc={q1}")
    aug_tags.append(f"jpeg_q={jpeg_q}")

    alpha_u8 = np.clip(np.round(alpha_arr * 255.0), 0, 255).astype(np.uint8)
    alpha_out = Image.fromarray(alpha_u8, mode="L")

    return comp_img, alpha_out, jpeg_q, ";".join(aug_tags)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compose augmented portrait matting dataset with source-grouped train/val split."
    )
    parser.add_argument(
        "--fg-dir",
        type=Path,
        required=True,
        help="Directory containing foreground images.",
    )
    parser.add_argument(
        "--alpha-dir",
        type=Path,
        required=True,
        help="Directory containing matching grayscale alpha .png mattes.",
    )
    parser.add_argument(
        "--bg-dir",
        type=Path,
        required=True,
        help="Directory containing background images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory (creates images/, alphas/, split.csv, compose_log.csv).",
    )
    parser.add_argument(
        "--qc-csv",
        type=Path,
        default=None,
        help="Optional QC CSV from qc_alpha.py; if provided, only status=='pass' samples are used.",
    )
    parser.add_argument(
        "--num-per-fg",
        type=int,
        default=10,
        help="Number of random composites per foreground image (default: 10).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Fraction of unique foreground sources assigned to val (default: 0.05).",
    )
    parser.add_argument(
        "--source-key",
        type=str,
        default="prefix",
        help=(
            "Rule to extract source/person ID from filename for group split: "
            "'prefix' (default, split on '_' or '-'), 'stem', 'delim:<sep>:<count>', "
            "or 'regex:<pattern>'."
        ),
    )
    parser.add_argument(
        "--output-size",
        type=str,
        default=None,
        help="Optional fixed output size WxH (e.g. '768x1024'). Default: keep foreground size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master random seed for reproducible split and augmentations (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    for label, d in [("--fg-dir", args.fg_dir), ("--alpha-dir", args.alpha_dir), ("--bg-dir", args.bg_dir)]:
        if not d.is_dir():
            print(f"ERROR: {label} does not exist: {d}", file=sys.stderr)
            return 1

    if args.num_per_fg <= 0:
        print("ERROR: --num-per-fg must be > 0", file=sys.stderr)
        return 1

    out_size: tuple[int, int] | None = None
    if args.output_size:
        parts = args.output_size.lower().split("x")
        if len(parts) != 2:
            print(f"ERROR: --output-size must be WxH, got: {args.output_size}", file=sys.stderr)
            return 1
        out_size = (int(parts[0]), int(parts[1]))

    fg_candidates = list_images(args.fg_dir)
    if args.qc_csv is not None:
        passed_set = load_qc_pass_set(args.qc_csv)
        fg_candidates = [p for p in fg_candidates if p.name in passed_set]

    valid_pairs: list[tuple[Path, Path]] = []
    for fg_p in fg_candidates:
        al_p = find_alpha(args.alpha_dir, fg_p.stem)
        if al_p is not None:
            valid_pairs.append((fg_p, al_p))

    if not valid_pairs:
        print("ERROR: no valid (foreground, alpha) pairs found.", file=sys.stderr)
        return 1

    bg_paths = list_images(args.bg_dir)
    if not bg_paths:
        print(f"ERROR: no background images found in {args.bg_dir}", file=sys.stderr)
        return 1

    fg_paths = [p for p, _ in valid_pairs]
    file_to_split, file_to_source = split_by_source(
        fg_paths=fg_paths,
        source_rule=args.source_key,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    out_images_dir = args.output_dir / "images"
    out_alphas_dir = args.output_dir / "alphas"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_alphas_dir.mkdir(parents=True, exist_ok=True)

    # Write split.csv
    split_csv_path = args.output_dir / "split.csv"
    with split_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "source_key", "split"])
        writer.writeheader()
        for fg_p in fg_paths:
            writer.writerow(
                {
                    "filename": fg_p.name,
                    "source_key": file_to_source[fg_p.name],
                    "split": file_to_split[fg_p.name],
                }
            )

    master_rng = random.Random(args.seed)
    log_rows: list[dict[str, str]] = []

    for fg_p, al_p in valid_pairs:
        split_name = file_to_split[fg_p.name]
        source_key = file_to_source[fg_p.name]

        with Image.open(fg_p) as raw_fg:
            fg_rgb = ImageOps.exif_transpose(raw_fg).convert("RGB")
        with Image.open(al_p) as raw_al:
            al_l = raw_al.convert("L")
            if al_l.size != fg_rgb.size:
                al_l = al_l.resize(fg_rgb.size, Image.Resampling.BILINEAR)
            alpha_f = Image.fromarray(np.asarray(al_l, dtype=np.float32) / 255.0, mode="F")

        for k in range(1, args.num_per_fg + 1):
            sample_seed = master_rng.randint(0, 2**31 - 1)
            bg_p = master_rng.choice(bg_paths)

            with Image.open(bg_p) as raw_bg:
                bg_rgb = ImageOps.exif_transpose(raw_bg).convert("RGB")

            comp_img, alpha_out, jpeg_q, aug_summary = compose_one(
                fg_rgb=fg_rgb,
                alpha_f=alpha_f,
                bg_rgb=bg_rgb,
                sample_seed=sample_seed,
                out_size=out_size,
            )

            out_stem = f"{fg_p.stem}__{k:03d}"
            img_name = f"{out_stem}.jpg"
            al_name = f"{out_stem}.png"
            comp_img.save(out_images_dir / img_name, format="JPEG", quality=jpeg_q)
            alpha_out.save(out_alphas_dir / al_name, format="PNG")

            log_rows.append(
                {
                    "output_image": f"images/{img_name}",
                    "output_alpha": f"alphas/{al_name}",
                    "fg_file": fg_p.name,
                    "source_key": source_key,
                    "bg_file": bg_p.name,
                    "split": split_name,
                    "seed": str(sample_seed),
                    "augmentations": aug_summary,
                }
            )

    log_csv_path = args.output_dir / "compose_log.csv"
    with log_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "output_image",
                "output_alpha",
                "fg_file",
                "source_key",
                "bg_file",
                "split",
                "seed",
                "augmentations",
            ],
        )
        writer.writeheader()
        writer.writerows(log_rows)

    n_train = sum(1 for r in log_rows if r["split"] == "train")
    n_val = sum(1 for r in log_rows if r["split"] == "val")
    print(
        f"[compose] done: fg_used={len(valid_pairs)} bg_pool={len(bg_paths)} "
        f"total_outputs={len(log_rows)} (train={n_train}, val={n_val}) "
        f"-> {args.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
