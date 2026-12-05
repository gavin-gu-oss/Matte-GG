#!/usr/bin/env python3
"""Export a MODNet checkpoint to ONNX (fp32 + fp16) — Matte-GG stage-1 delivery.

Protocol (Neon ruling 2026-11-26, stage-1 final; task-book export section):
- Source weights: stage-1 best checkpoint ``epoch18-best.ckpt`` (= epoch 17 best).
  The loader HARD-asserts ``ck["epoch"] == 17`` and
  ``abs(ck["best_val_mse"] - 0.000363) < 1e-6``. Never use the epoch-22
  ``last.ckpt`` as export source.
- Alternative source ``--source official`` exports the official MODNet weights A
  (``modnet_photographic_portrait_matting.ckpt``, ``module.``-prefixed state
  dict); used only to render A alphas for worst-10 comparison panels.
- Architecture: official ZHKKKe/MODNet, unmodified. The exported graph is a
  thin wrapper returning only the matte (``model(x, True)[2]``); no layer,
  no weight, no preprocessing is changed.
- fp32 ONNX: opset 13, dynamic H/W, input ``input`` (1x3xHxW, fp32, [-1, 1]),
  output ``output`` (1x1xHxW, fp32). PyTorch vs ORT fp32 outputs must satisfy
  ``max_abs_diff <= 1e-4`` on a seeded input (asserted; dynamic shape also
  verified on a second resolution).
- fp16 ONNX: ``onnxconverter-common`` with ``keep_io_types=True`` (I/O stay
  fp32, so ``eval/evaluate.py`` and the mini-program drop-in work unchanged).

Usage (Colab T4):
    python3 export_onnx.py --ckpt epoch18-best.ckpt --out-dir out/models
    python3 export_onnx.py --source official --ckpt modnet_a.ckpt --out-dir out/models_a
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_modnet_src(explicit: str, repo_root: Path) -> Path:
    """Find official MODNet source (src/models/modnet.py); clone if missing."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("GG_MODNET_SRC")
    if env:
        candidates.append(Path(env))
    candidates += [
        repo_root / "third_party" / "MODNet",
        Path("/content/MODNet"),
        Path("/tmp/MODNet"),
        Path.cwd() / "MODNet",
    ]
    for c in candidates:
        if (c / "src" / "models" / "modnet.py").is_file():
            return c
    target = repo_root / "third_party" / "MODNet"
    log(f"MODNet source not found; cloning official repo -> {target}")
    r = subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ZHKKKe/MODNet", str(target)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git clone MODNet failed: {r.stderr[-500:]}")
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description="Export MODNet checkpoint to ONNX fp32+fp16")
    ap.add_argument("--ckpt", type=Path, required=True,
                    help="Checkpoint file (stage-1 best ckpt or official A ckpt)")
    ap.add_argument("--source", choices=["stage1", "official"], default="stage1",
                    help="stage1: hard-assert epoch==17/best_val_mse~=0.000363; "
                         "official: strip 'module.' prefix, no epoch assertions")
    ap.add_argument("--modnet-src", default="",
                    help="Path to official MODNet source tree (cloned if missing)")
    ap.add_argument("--out-dir", type=Path, default=Path("out/models"))
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--model-name", default="ggmatte_stage1_epoch17",
                    help="Stem for the exported ONNX files")
    args = ap.parse_args()

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    repo_root = Path(__file__).resolve().parent.parent
    modnet_src = resolve_modnet_src(args.modnet_src, repo_root)
    log(f"MODNet source: {modnet_src}")
    sys.path.insert(0, str(modnet_src))
    from src.models.modnet import MODNet

    # ---- load checkpoint with hard assertions (stage-1 only)
    log(f"loading checkpoint: {args.ckpt}")
    ck = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    if args.source == "stage1":
        assert ck["epoch"] == 17, f"WRONG SOURCE: ckpt epoch={ck['epoch']}, expected 17"
        assert abs(float(ck["best_val_mse"]) - 0.000363) < 1e-6, (
            f"WRONG SOURCE: best_val_mse={ck['best_val_mse']}, expected 0.000363")
        sd = ck["model"]
        assert not any(k.startswith("module.") for k in sd), \
            "stage-1 ckpt must not carry 'module.' prefix"
        log(f"assertions OK: epoch=17, best_val_mse={ck['best_val_mse']:.6f}")
    else:
        sd = ck if isinstance(ck, dict) and "model" not in ck else ck.get("model", ck)
        sd = {(k[len("module."):] if k.startswith("module.") else k): v
              for k, v in sd.items()}
        log("official A ckpt: 'module.' prefix stripped")

    model = MODNet(backbone_pretrained=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert len(missing) == 0 and len(unexpected) == 0, (
        f"ckpt load not clean: missing={missing[:5]} unexpected={unexpected[:5]}")
    log(f"ckpt loaded clean (keys={len(sd)})")
    model.eval()

    class MODNetInference(nn.Module):
        """Thin wrapper: return only the matte (3rd output of inference forward)."""
        def __init__(self, modnet: nn.Module):
            super().__init__()
            self.modnet = modnet

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.modnet(x, True)
            return out[2] if isinstance(out, (tuple, list)) else out

    wrapped = MODNetInference(model)
    wrapped.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = args.out_dir / f"{args.model_name}_fp32.onnx"
    fp16_path = args.out_dir / f"{args.model_name}_fp16.onnx"

    # ---- fp32 export (opset 13, dynamic H/W, batch fixed at 1)
    dummy = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        torch_out = wrapped(dummy)
    assert torch_out.shape == (1, 1, 512, 512), f"unexpected torch output {torch_out.shape}"
    assert torch.isfinite(torch_out).all(), "torch output contains NaN/Inf"
    log(f"torch forward OK: shape={tuple(torch_out.shape)}")

    torch.onnx.export(
        wrapped, dummy, str(fp32_path),
        input_names=["input"], output_names=["output"],
        opset_version=args.opset,
        dynamic_axes={"input": {2: "H", 3: "W"}, "output": {2: "H", 3: "W"}},
        do_constant_folding=True, dynamo=False,
    )
    log(f"fp32 ONNX exported: {fp32_path}")

    # ---- fp32 verification: checker + ORT parity (<= 1e-4) + dynamic shape
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)
    assert onnx_model.opset_import[0].version >= 13, "opset < 13"
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    assert in_name == "input" and out_name == "output", \
        f"I/O names wrong: {in_name}/{out_name}"
    assert sess.get_inputs()[0].type == "tensor(float)", "input must be fp32"
    ort_out = sess.run([out_name], {in_name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ort_out - torch_out.numpy())))
    log(f"ORT parity: max_abs_diff={max_diff:.3e} (limit 1e-4)")
    assert max_diff <= 1e-4, f"ORT parity FAILED: {max_diff} > 1e-4"
    assert np.isfinite(ort_out).all(), "ORT fp32 output contains NaN/Inf"

    dummy2 = torch.randn(1, 3, 480, 640)
    ort_out2 = sess.run([out_name], {in_name: dummy2.numpy()})[0]
    assert ort_out2.shape == (1, 1, 480, 640), f"dynamic shape failed: {ort_out2.shape}"
    assert np.isfinite(ort_out2).all(), "ORT fp32 dynamic output contains NaN/Inf"
    log("dynamic H/W verified: 480x640 output shape OK")

    # ---- fp16 conversion (keep I/O fp32)
    from onnxconverter_common import float16 as f16
    fp16_model = f16.convert_float_to_float16(onnx_model, keep_io_types=True)
    onnx.save(fp16_model, str(fp16_path))
    log(f"fp16 ONNX converted (keep_io_types=True): {fp16_path}")

    sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    assert sess16.get_inputs()[0].type == "tensor(float)", "fp16 I/O must stay fp32"
    ort16_out = sess16.run(
        [sess16.get_outputs()[0].name],
        {sess16.get_inputs()[0].name: dummy.numpy()})[0]
    assert np.isfinite(ort16_out).all(), "ORT fp16 output contains NaN/Inf"
    fp16_vs_fp32 = float(np.max(np.abs(ort16_out - ort_out)))
    log(f"fp16 vs fp32 ORT max_abs_diff={fp16_vs_fp32:.3e} (informational)")

    fp32_bytes = fp32_path.stat().st_size
    fp16_bytes = fp16_path.stat().st_size
    log(f"sizes: fp32={fp32_bytes/1e6:.2f} MB, fp16={fp16_bytes/1e6:.2f} MB "
        f"(deploy limit fp16 <= 15.0 MB)")

    report = {
        "source": args.source,
        "ckpt": str(args.ckpt),
        "ckpt_epoch": int(ck["epoch"]) if args.source == "stage1" else None,
        "ckpt_best_val_mse": float(ck["best_val_mse"]) if args.source == "stage1" else None,
        "opset": args.opset,
        "fp32_onnx": str(fp32_path),
        "fp16_onnx": str(fp16_path),
        "fp32_bytes": fp32_bytes,
        "fp16_bytes": fp16_bytes,
        "fp16_mb": round(fp16_bytes / 1e6, 3),
        "ort_parity_max_abs_diff": max_diff,
        "ort_parity_limit": 1e-4,
        "fp16_vs_fp32_max_abs_diff": fp16_vs_fp32,
        "dynamic_hw_verified": "480x640",
        "finite": True,
    }
    report_path = args.out_dir / f"{args.model_name}_export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"export report: {report_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
