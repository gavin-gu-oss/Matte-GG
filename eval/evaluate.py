#!/usr/bin/env python3
"""Unified baseline evaluation script for Matte-GG portrait matting models.

Evaluates ONNX portrait matting models (e.g., official MODNet, HivisionIDPhotos
hivision_modnet.onnx, and Matte-GG) under a unified resize, post-processing, and
metric protocol on PPM-100 and ID-Test datasets.

Metrics (alpha in [0, 1]):
  - MSE: full-image per-pixel mean squared error
  - SAD: per-image sum(|pred - gt|) / 1000.0, averaged across dataset
  - Edge-band MSE: MSE inside the region (0 < gt < 1) dilated by 10px via
    Pillow ImageFilter.MaxFilter(21)
  - Composite L1 Error: mean RGB L1 error (0-255 scale) inside the edge band
    when compositing foreground onto Pure White (255, 255, 255), ID Blue
    (67, 142, 219), and ID Red (255, 0, 0), averaged over the 3 backgrounds
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

# ---------------------------------------------------------------------------
# Official Preprocessing Configurations
# ---------------------------------------------------------------------------
# All model-specific preprocessing differences are centralized here.
# Note: Resize (short side = 512, both sides rounded down to multiples of 32)
# and post-processing (bilinear resize to original size, clip to [0, 1]) are
# unified across all models per the Matte-GG evaluation protocol.
PREPROCESS_CONFIGS: dict[str, dict[str, Any]] = {
    "modnet": {
        # Source: ZHKKKe/MODNet — onnx/inference_onnx.py
        #   - Color order: RGB (cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        #   - Normalization: (im - 127.5) / 127.5  (equivalent to im / 127.5 - 1.0)
        #   - Official ONNX input tensor name: "input" (resolved dynamically at runtime)
        #   - Official ref_size: 512, dimensions aligned to multiples of 32
        "description": "Official MODNet ONNX preprocessing (ZHKKKe/MODNet onnx/inference_onnx.py)",
        "source": "https://github.com/ZHKKKe/MODNet/blob/master/onnx/inference_onnx.py",
        "color_order": "RGB",
        "norm_formula": "im / 127.5 - 1.0",
        "mean": None,
        "std": None,
        "expected_input_name": "input",
        "ref_size": 512,
        "size_divisor": 32,
        "resize_interpolation": "bilinear",
    },
    "hivision": {
        # Source: Zeyi-Lin/HivisionIDPhotos
        #   - hivision/creator/human_matting.py (read_modnet_image, get_modnet_matting)
        #   - hivision/creator/tensor2numpy.py (NNormalize, NTo_Tensor, NUnsqueeze)
        #   - deploy_api.py:L74 & demo/processor.py (RGB input to IDCreator)
        # Normalization:
        #   im = array / 255.0
        #   im = (im - [0.5, 0.5, 0.5]) / [0.5, 0.5, 0.5]  -> [-1.0, 1.0]
        # Differences vs upstream HivisionIDPhotos noted in eval/README.md:
        #   1) Upstream read_modnet_image stretches directly to (512, 512); here we
        #      apply the unified short-side=512 + multiple-of-32 resize rule.
        #   2) Upstream extract_human applies hollow_out_fix post-processing; here we
        #      apply unified post-processing (bilinear resize + clip [0, 1]).
        #   3) Upstream WebUI & /idphoto API feed RGB while CLI inference.py feeds BGR
        #      from cv2.imread; we use RGB consistent with MODNet architecture and API/WebUI.
        "description": "HivisionIDPhotos MODNet preprocessing (hivision/creator/human_matting.py & tensor2numpy.py)",
        "source": "https://github.com/Zeyi-Lin/HivisionIDPhotos/blob/master/hivision/creator/human_matting.py",
        "color_order": "RGB",
        "norm_formula": "(im / 255.0 - 0.5) / 0.5",
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "expected_input_name": "input",
        "ref_size": 512,
        "size_divisor": 32,
        "resize_interpolation": "bilinear",
    },
}

# Standard ID photo background colors (R, G, B) in [0, 255]
COMPOSITE_BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "blue": (67, 142, 219),
    "red": (255, 0, 0),
}

# Supported image file extensions (case-insensitive)
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# Edge-band dilation kernel: MaxFilter(21) -> radius = (21 - 1) // 2 = 10 px
EDGE_DILATION_KERNEL_SIZE = 21


def compute_resized_dims(
    width: int, height: int, ref_size: int = 512, divisor: int = 32
) -> tuple[int, int]:
    """Scale short side to ref_size and floor both dimensions to multiples of divisor."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: ({width}, {height})")

    if width >= height:
        rh = ref_size
        rw = int(width / height * ref_size)
    else:
        rw = ref_size
        rh = int(height / width * ref_size)

    rw = max(divisor, rw - (rw % divisor))
    rh = max(divisor, rh - (rh % divisor))
    return rw, rh


def preprocess_image(
    rgb_image: Image.Image,
    model_type: str,
    input_dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Preprocess an RGB PIL image according to model_type and unified resize rule.

    Returns:
        tensor: NCHW numpy array of shape (1, 3, infer_h, infer_w)
        (infer_w, infer_h): dimensions fed to the ONNX model
    """
    cfg = PREPROCESS_CONFIGS[model_type]
    orig_w, orig_h = rgb_image.size
    infer_w, infer_h = compute_resized_dims(
        orig_w, orig_h, ref_size=cfg["ref_size"], divisor=cfg["size_divisor"]
    )

    resized = rgb_image.resize((infer_w, infer_h), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if cfg["color_order"] == "BGR":
        arr = arr[:, :, ::-1]

    if model_type == "modnet":
        # MODNet official: im / 127.5 - 1.0  (equivalently (im - 127.5) / 127.5)
        arr = arr / np.float32(127.5) - np.float32(1.0)
    elif model_type == "hivision":
        # HivisionIDPhotos NNormalize: (im / 255.0 - mean) / std
        mean = np.asarray(cfg["mean"], dtype=np.float32)
        std = np.asarray(cfg["std"], dtype=np.float32)
        arr = (arr / np.float32(255.0) - mean) / std
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    # HWC -> NCHW
    tensor = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    tensor = np.ascontiguousarray(tensor, dtype=input_dtype)
    return tensor, (infer_w, infer_h)


def postprocess_alpha(
    raw_output: np.ndarray, orig_size: tuple[int, int]
) -> np.ndarray:
    """Unified post-processing: squeeze to 2D, bilinear resize to orig_size, clip [0, 1]."""
    alpha = np.asarray(raw_output, dtype=np.float32)
    alpha = np.squeeze(alpha)
    if alpha.ndim == 3:
        # Handle unexpected multi-channel output gracefully (CHW or HWC)
        if alpha.shape[0] <= 4 and alpha.shape[0] < alpha.shape[1]:
            alpha = alpha[0]
        else:
            alpha = alpha[:, :, 0]
    if alpha.ndim != 2:
        raise ValueError(
            f"Expected 2D alpha after squeeze, got shape {alpha.shape} (raw {raw_output.shape})"
        )

    orig_w, orig_h = orig_size
    if alpha.shape != (orig_h, orig_w):
        alpha_pil = Image.fromarray(alpha, mode="F")
        alpha_pil = alpha_pil.resize((orig_w, orig_h), resample=Image.Resampling.BILINEAR)
        alpha = np.asarray(alpha_pil, dtype=np.float32)

    return np.clip(alpha, 0.0, 1.0)


def load_gt_alpha(
    alpha_path: Path, target_size: tuple[int, int]
) -> tuple[np.ndarray, bool]:
    """Load ground-truth alpha matte in [0, 1] float32, resizing via bilinear if needed."""
    with Image.open(alpha_path) as im:
        if im.mode == "F":
            arr = np.asarray(im, dtype=np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
        elif im.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(im, dtype=np.float32)
            scale = 65535.0 if arr.max() > 255.0 else 255.0
            arr = arr / scale
        elif im.mode in ("RGBA", "LA"):
            alpha_ch = np.asarray(im.getchannel("A"), dtype=np.float32)
            # If the alpha channel carries actual transparency variation, use it;
            # otherwise fall back to luminance (e.g., matte saved as opaque RGBA).
            if alpha_ch.min() < 255.0:
                arr = alpha_ch / 255.0
            else:
                arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        else:
            arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0

    target_w, target_h = target_size
    was_resized = False
    if arr.shape != (target_h, target_w):
        was_resized = True
        pil_gt = Image.fromarray(arr.astype(np.float32), mode="F")
        pil_gt = pil_gt.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(pil_gt, dtype=np.float32)

    return np.clip(arr, 0.0, 1.0), was_resized


def build_edge_band(gt_alpha: np.ndarray) -> np.ndarray:
    """Compute edge band: strict (0, 1) GT alpha region dilated outward by 10px.

    Uses Pillow's ImageFilter.MaxFilter(21) without scipy or opencv.
    """
    strict_trans = (gt_alpha > 0.0) & (gt_alpha < 1.0)
    mask_u8 = (strict_trans.astype(np.uint8) * 255)
    dilated = Image.fromarray(mask_u8, mode="L").filter(
        ImageFilter.MaxFilter(EDGE_DILATION_KERNEL_SIZE)
    )
    return np.asarray(dilated) > 0


def compute_metrics(
    img_rgb: np.ndarray, pred_alpha: np.ndarray, gt_alpha: np.ndarray
) -> dict[str, float | int]:
    """Compute MSE, SAD, edge-band MSE, and 3-background composite L1 error."""
    diff = pred_alpha - gt_alpha
    mse = float(np.mean(diff * diff))
    sad = float(np.sum(np.abs(diff)) / 1000.0)

    edge_band = build_edge_band(gt_alpha)
    edge_pixels = int(np.count_nonzero(edge_band))

    if edge_pixels == 0:
        return {
            "edge_pixels": 0,
            "mse": mse,
            "sad": sad,
            "edge_mse": float("nan"),
            "composite_l1": float("nan"),
            "composite_l1_white": float("nan"),
            "composite_l1_blue": float("nan"),
            "composite_l1_red": float("nan"),
        }

    edge_diff = diff[edge_band]
    edge_mse = float(np.mean(edge_diff * edge_diff))

    # Extract edge-band pixels once for fast and exact compositing
    fg_edge = img_rgb[edge_band].astype(np.float32)  # (N_edge, 3), 0-255 scale
    pred_edge = pred_alpha[edge_band][:, None]       # (N_edge, 1), 0-1 scale
    gt_edge = gt_alpha[edge_band][:, None]           # (N_edge, 1), 0-1 scale

    comp_errors: dict[str, float] = {}
    for bg_name, bg_rgb in COMPOSITE_BACKGROUNDS.items():
        bg = np.asarray(bg_rgb, dtype=np.float32)[None, :]  # (1, 3)
        comp_pred = pred_edge * fg_edge + (1.0 - pred_edge) * bg
        comp_gt = gt_edge * fg_edge + (1.0 - gt_edge) * bg
        # Mean L1 across edge pixels and all 3 RGB channels (0-255 scale)
        comp_errors[bg_name] = float(np.mean(np.abs(comp_pred - comp_gt)))

    composite_l1 = float(
        (comp_errors["white"] + comp_errors["blue"] + comp_errors["red"]) / 3.0
    )

    return {
        "edge_pixels": edge_pixels,
        "mse": mse,
        "sad": sad,
        "edge_mse": edge_mse,
        "composite_l1": composite_l1,
        "composite_l1_white": comp_errors["white"],
        "composite_l1_blue": comp_errors["blue"],
        "composite_l1_red": comp_errors["red"],
    }


def discover_pairs(
    image_dir: Path, alpha_dir: Path
) -> tuple[list[tuple[Path, Path]], list[str], list[str]]:
    """Pair images and ground-truth alphas by filename stem (different extensions allowed)."""
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not alpha_dir.is_dir():
        raise FileNotFoundError(f"Alpha directory not found: {alpha_dir}")

    def index_dir(directory: Path) -> dict[str, Path]:
        mapping: dict[str, Path] = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
                stem = path.stem
                if stem in mapping:
                    raise ValueError(
                        f"Duplicate stem '{stem}' in {directory}: "
                        f"{mapping[stem].name} and {path.name}"
                    )
                mapping[stem] = path
        return mapping

    images = index_dir(image_dir)
    alphas = index_dir(alpha_dir)

    common_stems = sorted(set(images.keys()) & set(alphas.keys()))
    missing_alpha = sorted(set(images.keys()) - set(alphas.keys()))
    missing_image = sorted(set(alphas.keys()) - set(images.keys()))

    pairs = [(images[s], alphas[s]) for s in common_stems]
    return pairs, missing_alpha, missing_image


def select_providers(provider_choice: str) -> list[str]:
    """Resolve ONNX Runtime execution providers."""
    available = ort.get_available_providers()
    if provider_choice == "cpu":
        return ["CPUExecutionProvider"]
    if provider_choice == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider requested but unavailable. Available: {available}"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    # auto
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def resolve_input_dtype(ort_type_str: str) -> np.dtype:
    """Map ONNX Runtime tensor element type string to numpy dtype."""
    if "float16" in ort_type_str:
        return np.dtype(np.float16)
    if "double" in ort_type_str:
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def safe_nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.mean(valid))


def safe_nanstd(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.std(valid))


def format_table(summary: dict[str, Any]) -> str:
    """Format evaluation summary as a readable stdout table."""
    s = summary["summary"]
    rows = [
        ("Model", str(summary["model"])),
        ("Model Type", str(summary["model_type"])),
        ("Dataset", str(summary["dataset"])),
        ("Samples Evaluated", str(summary["num_images"])),
        ("GT Alpha Resized", str(summary["num_gt_resized"])),
        ("MSE (full image)", f"{s['mse']:.6f}"),
        ("SAD (sum|diff|/1000)", f"{s['sad']:.4f}"),
        ("Edge-Band MSE (10px)", f"{s['edge_mse']:.6f}"),
        ("Composite L1 (3-bg avg)", f"{s['composite_l1']:.4f}"),
        ("  - White (255,255,255)", f"{s['composite_l1_white']:.4f}"),
        ("  - Blue  (67,142,219)", f"{s['composite_l1_blue']:.4f}"),
        ("  - Red   (255,0,0)", f"{s['composite_l1_red']:.4f}"),
        ("Elapsed Time (s)", f"{summary['runtime_sec']:.2f}"),
    ]
    col1_w = max(len(k) for k, _ in rows)
    col2_w = max(len(v) for _, v in rows)
    sep = f"+-{'-' * col1_w}-+-{'-' * col2_w}-+"
    lines = [
        sep,
        f"| {'Metric'.ljust(col1_w)} | {'Value'.ljust(col2_w)} |",
        sep,
    ]
    for k, v in rows:
        lines.append(f"| {k.ljust(col1_w)} | {v.ljust(col2_w)} |")
    lines.append(sep)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Matte-GG unified baseline evaluation script for ONNX portrait matting "
            "models (MODNet / HivisionIDPhotos / Matte-GG) on PPM-100 and ID-Test."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the ONNX model file (.onnx).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=sorted(PREPROCESS_CONFIGS.keys()),
        help="Model preprocessing profile: 'modnet' (official MODNet) or 'hivision' (HivisionIDPhotos).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help=(
            "Dataset root directory containing images/ and alpha/ subdirectories "
            "(matched by filename stem; png/jpg supported). Can be overridden by "
            "--image-dir and --alpha-dir."
        ),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Optional override for input RGB images directory (default: <dataset>/images).",
    )
    parser.add_argument(
        "--alpha-dir",
        type=Path,
        default=None,
        help="Optional override for ground-truth alpha directory (default: <dataset>/alpha).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output CSV path for per-image metrics "
            "(default: ./eval_result_<model-type>.csv). A companion .json summary "
            "file is always written alongside with the same stem."
        ),
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="ONNX Runtime execution provider selection.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    model_path: Path = args.model
    if not model_path.is_file():
        print(f"[ERROR] Model file not found: {model_path}", file=sys.stderr)
        return 1

    image_dir = args.image_dir if args.image_dir is not None else args.dataset / "images"
    alpha_dir = args.alpha_dir if args.alpha_dir is not None else args.dataset / "alpha"
    output_csv = (
        args.output
        if args.output is not None
        else Path(f"eval_result_{args.model_type}.csv")
    )
    output_json = output_csv.with_suffix(".json")

    pairs, missing_alpha, missing_image = discover_pairs(image_dir, alpha_dir)
    if missing_alpha:
        print(
            f"[WARN] {len(missing_alpha)} image(s) without matching alpha (skipped): "
            f"{missing_alpha[:5]}{'...' if len(missing_alpha) > 5 else ''}",
            file=sys.stderr,
        )
    if missing_image:
        print(
            f"[WARN] {len(missing_image)} alpha(s) without matching image (skipped): "
            f"{missing_image[:5]}{'...' if len(missing_image) > 5 else ''}",
            file=sys.stderr,
        )
    if not pairs:
        print(
            f"[ERROR] No matched image/alpha pairs found in {image_dir} and {alpha_dir}",
            file=sys.stderr,
        )
        return 1

    providers = select_providers(args.provider)
    session = ort.InferenceSession(str(model_path), providers=providers)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    input_name = input_meta.name
    output_name = output_meta.name
    input_dtype = resolve_input_dtype(input_meta.type)

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    num_gt_resized = 0
    num_empty_edge = 0

    for img_path, alpha_path in pairs:
        with Image.open(img_path) as raw_im:
            rgb_im = raw_im.convert("RGB")
            orig_w, orig_h = rgb_im.size
            img_rgb_np = np.asarray(rgb_im, dtype=np.float32)

        input_tensor, (infer_w, infer_h) = preprocess_image(
            rgb_im, model_type=args.model_type, input_dtype=input_dtype
        )
        raw_pred = session.run([output_name], {input_name: input_tensor})[0]
        pred_alpha = postprocess_alpha(raw_pred, orig_size=(orig_w, orig_h))

        gt_alpha, gt_resized = load_gt_alpha(alpha_path, target_size=(orig_w, orig_h))
        if gt_resized:
            num_gt_resized += 1

        metrics = compute_metrics(img_rgb_np, pred_alpha, gt_alpha)
        if metrics["edge_pixels"] == 0:
            num_empty_edge += 1
            print(
                f"[WARN] Empty edge band (no strict 0 < gt < 1 pixels) for {img_path.name}",
                file=sys.stderr,
            )

        records.append(
            {
                "image": img_path.name,
                "alpha": alpha_path.name,
                "orig_w": orig_w,
                "orig_h": orig_h,
                "infer_w": infer_w,
                "infer_h": infer_h,
                **metrics,
            }
        )

    elapsed = time.perf_counter() - t0

    # Write per-image CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image",
        "alpha",
        "orig_w",
        "orig_h",
        "infer_w",
        "infer_h",
        "edge_pixels",
        "mse",
        "sad",
        "edge_mse",
        "composite_l1",
        "composite_l1_white",
        "composite_l1_blue",
        "composite_l1_red",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Compute dataset summary
    metric_keys = [
        "mse",
        "sad",
        "edge_mse",
        "composite_l1",
        "composite_l1_white",
        "composite_l1_blue",
        "composite_l1_red",
    ]
    summary_means = {k: safe_nanmean([float(r[k]) for r in records]) for k in metric_keys}
    summary_stds = {k: safe_nanstd([float(r[k]) for r in records]) for k in metric_keys}

    import PIL

    summary_payload: dict[str, Any] = {
        "model": str(model_path),
        "model_type": args.model_type,
        "input_name": input_name,
        "input_type": input_meta.type,
        "output_name": output_name,
        "providers": session.get_providers(),
        "dataset": str(args.dataset),
        "image_dir": str(image_dir),
        "alpha_dir": str(alpha_dir),
        "num_images": len(records),
        "num_gt_resized": num_gt_resized,
        "num_empty_edge_band": num_empty_edge,
        "preprocess_config": PREPROCESS_CONFIGS[args.model_type],
        "edge_dilation_kernel": EDGE_DILATION_KERNEL_SIZE,
        "composite_backgrounds_rgb": {
            k: list(v) for k, v in COMPOSITE_BACKGROUNDS.items()
        },
        "summary": summary_means,
        "std": summary_stds,
        "runtime_sec": round(elapsed, 4),
        "output_csv": str(output_csv),
        "output_json": str(output_json),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "onnxruntime": ort.__version__,
        },
    }

    with output_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(format_table(summary_payload))
    print(f"CSV saved to:  {output_csv}")
    print(f"JSON saved to: {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
