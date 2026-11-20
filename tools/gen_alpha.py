#!/usr/bin/env python3
"""Generate portrait alpha mattes using official BiRefNet-portrait with TTA.

Uses Hugging Face `ZhengPeng7/BiRefNet-portrait` (MIT) loaded via
`transformers.AutoModelForImageSegmentation(..., trust_remote_code=True)`.
Weights are downloaded to the default external Hugging Face cache and never
stored inside the repository.

Official BiRefNet preprocessing:
  - Convert to RGB
  - Resize to target resolution (official base: 1024x1024)
  - Scale to [0, 1] and normalize with ImageNet mean/std:
      mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)
Post-processing:
  - Take final output tensor `preds[-1]`, apply sigmoid
  - Bilinear resize back to original (W, H)
  - Average predictions across multi-scale + horizontal-flip TTA passes
  - Save 8-bit grayscale PNG alpha with the same stem as the input image
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageSegmentation

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
BASE_RESOLUTION = 1024
SIZE_DIVISOR = 32


def parse_scales(scales_str: str) -> list[int]:
    """Parse comma-separated scales into pixel side lengths aligned to 32.

    Values <= 4.0 are interpreted as scale factors relative to 1024 (e.g.
    `0.75,1.0,1.25` -> `768, 1024, 1280`). Values > 4 are interpreted directly
    as pixel side lengths (e.g. `768,1024,1280`).
    """
    raw_items = [s.strip() for s in scales_str.split(",") if s.strip()]
    if not raw_items:
        raise ValueError("--scales must contain at least one scale value.")

    resolved: list[int] = []
    for item in raw_items:
        val = float(item)
        if val <= 0:
            raise ValueError(f"Scale must be positive, got: {item}")
        px = int(round(val * BASE_RESOLUTION)) if val <= 4.0 else int(round(val))
        aligned = max(SIZE_DIVISOR, int(round(px / SIZE_DIVISOR)) * SIZE_DIVISOR)
        resolved.append(aligned)
    return resolved


def list_images(input_dir: Path) -> list[Path]:
    """Return sorted list of supported image files under input_dir."""
    return sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def preprocess_pil(img_rgb: Image.Image, size: int) -> torch.Tensor:
    """Official BiRefNet preprocessing: resize to (size, size) + ImageNet norm."""
    resized = img_rgb.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # H, W, 3
    arr = np.transpose(arr, (2, 0, 1))  # 3, H, W
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).unsqueeze(0)  # 1, 3, size, size


def extract_logits(outputs) -> torch.Tensor:
    """Extract final prediction logits tensor from BiRefNet forward output."""
    if isinstance(outputs, (list, tuple)):
        return outputs[-1]
    if hasattr(outputs, "logits"):
        return outputs.logits
    return outputs


def predict_single_pass(
    model: torch.nn.Module,
    img_rgb: Image.Image,
    scale: int,
    flip: bool,
    orig_size: tuple[int, int],
    device: torch.device,
) -> np.ndarray:
    """Run one forward pass (optionally flipped) and return HxW float32 alpha."""
    inp_img = img_rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else img_rgb
    tensor = preprocess_pil(inp_img, scale).to(device)

    with torch.inference_mode():
        out = model(tensor)
        logits = extract_logits(out)
        prob = logits.sigmoid().squeeze().detach().cpu().numpy().astype(np.float32)

    del tensor, out, logits

    if flip:
        prob = np.ascontiguousarray(prob[:, ::-1])

    prob_img = Image.fromarray(prob, mode="F").resize(orig_size, Image.Resampling.BILINEAR)
    alpha = np.asarray(prob_img, dtype=np.float32)
    return np.clip(alpha, 0.0, 1.0)


def predict_tta(
    model: torch.nn.Module,
    img_rgb: Image.Image,
    scales: Sequence[int],
    use_flip: bool,
    device: torch.device,
) -> tuple[np.ndarray, list[tuple[int, bool, float]]]:
    """Run multi-scale (+ optional horizontal flip) TTA and average predictions."""
    orig_w, orig_h = img_rgb.size
    flip_flags = [False, True] if use_flip else [False]

    acc = np.zeros((orig_h, orig_w), dtype=np.float32)
    pass_stats: list[tuple[int, bool, float]] = []
    count = 0

    for scale in scales:
        for flip in flip_flags:
            t0 = time.perf_counter()
            pred = predict_single_pass(
                model=model,
                img_rgb=img_rgb,
                scale=scale,
                flip=flip,
                orig_size=(orig_w, orig_h),
                device=device,
            )
            dt = time.perf_counter() - t0
            acc += pred
            count += 1
            pass_stats.append((scale, flip, dt))
            del pred
            gc.collect()

    alpha = np.clip(acc / float(count), 0.0, 1.0)
    return alpha, pass_stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate portrait alpha mattes using BiRefNet-portrait with TTA."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing foreground images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write grayscale .png alpha mattes.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ZhengPeng7/BiRefNet-portrait",
        help="Hugging Face model repo ID or local path (default: ZhengPeng7/BiRefNet-portrait).",
    )
    parser.add_argument(
        "--scales",
        type=str,
        default="768,1024,1280",
        help=(
            "Comma-separated TTA scales: pixel sizes (>4, e.g. '768,1024,1280') or "
            "factors relative to 1024 (<=4, e.g. '0.75,1.0,1.25'). Default: 768,1024,1280."
        ),
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal-flip TTA.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="Optional torch.set_num_threads value for CPU inference (0 = PyTorch default).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images whose output .png alpha already exists.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.input_dir.is_dir():
        print(f"ERROR: input directory does not exist: {args.input_dir}", file=sys.stderr)
        return 1

    scales = parse_scales(args.scales)
    use_flip = not args.no_flip
    images = list_images(args.input_dir)
    if not images:
        print(f"ERROR: no images found in {args.input_dir}", file=sys.stderr)
        return 1

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    num_passes = len(scales) * (2 if use_flip else 1)

    print(
        f"[gen_alpha] model={args.model} device={device} "
        f"scales={scales} flip={use_flip} passes_per_image={num_passes}",
        flush=True,
    )
    t_load0 = time.perf_counter()
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    t_load = time.perf_counter() - t_load0
    print(f"[gen_alpha] model loaded in {t_load:.2f}s", flush=True)

    processed = 0
    skipped = 0
    total_infer_sec = 0.0

    for idx, img_path in enumerate(images, start=1):
        out_path = args.output_dir / f"{img_path.stem}.png"
        if args.skip_existing and out_path.exists():
            print(f"[{idx}/{len(images)}] {img_path.name} -> skipped (exists)", flush=True)
            skipped += 1
            continue

        with Image.open(img_path) as raw_img:
            img_rgb = ImageOps.exif_transpose(raw_img).convert("RGB")

        t0 = time.perf_counter()
        alpha, pass_stats = predict_tta(
            model=model,
            img_rgb=img_rgb,
            scales=scales,
            use_flip=use_flip,
            device=device,
        )
        elapsed = time.perf_counter() - t0
        total_infer_sec += elapsed
        processed += 1

        alpha_u8 = np.round(alpha * 255.0).clip(0, 255).astype(np.uint8)
        Image.fromarray(alpha_u8, mode="L").save(out_path, format="PNG")

        detail = ", ".join(
            f"{s}{'F' if fl else ''}:{dt:.2f}s" for s, fl, dt in pass_stats
        )
        print(
            f"[{idx}/{len(images)}] {img_path.name} ({img_rgb.width}x{img_rgb.height}) "
            f"-> {out_path.name} | total={elapsed:.2f}s avg_pass={elapsed / num_passes:.2f}s "
            f"[{detail}]",
            flush=True,
        )

    avg_img = total_infer_sec / processed if processed > 0 else 0.0
    print(
        f"[gen_alpha] done: processed={processed} skipped={skipped} "
        f"total_tta_time={total_infer_sec:.2f}s avg_per_image={avg_img:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
