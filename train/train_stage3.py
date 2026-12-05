#!/usr/bin/env python3
"""Matte-GG Stage-3 anti-forgetting retraining of MODNet (formal training script).

Implements Neon ruling 2026-11-27 (review-20261127-neon.md, D1关卡2 + D5):

- Init from official MODNet weights A (``modnet_a.ckpt``); architecture
  unchanged (official ZHKKKe/MODNet source, unmodified). ``epoch 17``
  weights are NEVER used for SOC / stage-3 init (absolute ban).
- Data root is ONLY ``compose_log_all.csv`` filtered ``line != "flash"``:
  11,190 train / 590 ID-Val (asserted at load). NEVER reads
  ``v1.1-staging`` or loose D1 source dirs.
- 1:1 dual stream, batch 16 (8 compose + 8 U1-Sup real per step):
  compose stream = synthetic ID-train pairs; U1 stream = real photos with
  BiRefNet-portrait 2-pass TTA pseudo-label alpha (1024 + 1024F, filtered
  by ``qc_alpha.py``) from the frozen ``Real-Train / Real-Val`` manifest
  (95% / 5%, seed=42). The pseudo labels themselves are produced by the
  separate 11-28 08:20-09:40 T4 job; this script only defines the interface
  and the data loading. Formal runs FAIL FAST if the U1 manifest is missing.
- Freeze ``lr_branch.backbone`` BatchNorm (eval mode + requires_grad=False,
  re-applied after every ``model.train()`` call); differential LR:
  backbone 1e-5 / everything else 5e-5; L2-SP lambda=1e-3 against the
  init (A) weights; official MODNet three losses (same formulas as
  train_stage1.py), grad_clip=1.0; 12 epochs x 600 steps; seed 42;
  AMP autocast on CUDA, losses computed in fp32.
- Step 0: Epoch-0 (A) dual-Val anchor BEFORE any training step; both Val
  MSEs and composite L1s are written as the FIRST line of train_log.jsonl
  and to ``anchor.json`` in the checkpoint dir.
- Forgetting fuse: after Epoch 1, if ``Real-Val MSE > 1.15 x A_Real_val_mse``
  the run STOPS immediately (exit code 3, FORGETTING_FUSE_TRIGGERED logged).
- Checkpoints: ``best.ckpt`` (min combined Val MSE = mean of ID-Val MSE and
  Real-Val MSE) + Top-3 (``top3_epXX.ckpt`` + ``top3.json``) + ``ep12.ckpt``
  + per-epoch ``last.ckpt``; all synced to the Drive checkpoint dir when it
  is available.

Dry run:  python train_stage3.py --dry-run
  runs the Epoch-0 anchor on a limited Val subset, then --dry-run-steps
  training steps at the formal batch size, then one limited Val pass, and
  prints per-step time / peak VRAM and a DRYRUN_RESULT JSON line. No
  checkpoints are written in dry-run mode except a Drive write-probe file
  when the Drive dir is available. In dry-run mode the U1 stream may be
  omitted (--u1-sup-root ""), in which case the run is compose-only and
  the result is flagged "u1_stream": "disabled (dry-run only)".

U1-Sup manifest format (frozen by the 11-28 T4 pseudo-label job):
  CSV with columns ``image,alpha,split``; ``image``/``alpha`` are file
  names relative to the U1-Sup root (JPG original / PNG pseudo-label
  alpha); ``split`` is ``train`` (Real-Train) or ``val`` (Real-Val).
  If the ``split`` column is absent, the split is derived deterministically
  (sha256 of the image name + seed 42, val iff digest % 20 == 0 -> 5%).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------
# CONFIG (edit here for the formal run; every value is also a CLI option)
# --------------------------------------------------------------------------
CONFIG = {
    # compose-1183 package root (contains compose_log_all.csv + <line>/ dirs)
    "data_root": "/content/compose-1183",
    # official MODNet weights A (DataParallel state_dict, `module.` prefixed)
    "init_ckpt": "/content/weights/modnet_a.ckpt",
    # U1-Sup root: 1,000 real JPGs + BiRefNet pseudo-label alphas +
    # manifest-u1-sup-labeled.csv (image,alpha,split). Produced by the
    # 11-28 08:20-09:40 T4 job; formal runs fail fast if missing.
    "u1_sup_root": "/content/u1-sup",
    "u1_sup_manifest": "manifest-u1-sup-labeled.csv",
    # local checkpoint dir (relative to cwd if not absolute)
    "ckpt_dir": "ckpts_stage3",
    # Google Drive checkpoint dir; synced every epoch when the parent mount
    # exists, skipped with a warning otherwise (never crashes training).
    "drive_ckpt_dir": "/content/drive/MyDrive/ggmatte/stage3",
    # official MODNet source tree (src/models/modnet.py); cloned if missing
    "modnet_src": "",
    # locked hyper-parameters (Neon D1/D5 2026-11-27)
    "seed": 42,
    "image_size": 512,
    "batch_size": 16,          # 8 compose + 8 U1-Sup per step (1:1 dual stream)
    "epochs": 12,
    "steps_per_epoch": 600,
    "lr_backbone": 1e-5,       # params under lr_branch.backbone
    "lr_other": 5e-5,          # everything else
    "eta_min": 1e-6,
    "l2sp_lambda": 1e-3,       # L2-SP against init (A) weights
    "num_workers": 4,
    "semantic_scale": 10.0,
    "detail_scale": 10.0,
    "matte_scale": 1.0,
    "grad_clip": 1.0,
    "forgetting_ratio": 1.15,  # Real-Val MSE fuse: > 1.15 x A anchor stops run
    "u1_val_frac": 0.05,       # Real-Val share (95/5 split, seed=42)
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# MODNet official source
# --------------------------------------------------------------------------
def ensure_modnet_src(explicit: str, repo_root: Path) -> Path:
    candidates = []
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
        if (c / "src" / "models" / "modnet.py").exists():
            return c
    target = repo_root / "third_party" / "MODNet"
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"MODNet source not found; cloning official repo -> {target}")
    r = subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ZHKKKe/MODNet", str(target)],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or not (target / "src" / "models" / "modnet.py").exists():
        raise RuntimeError(f"git clone MODNet failed: {r.stderr[-500:]}")
    return target


# --------------------------------------------------------------------------
# Dataset loading (compose-1183, line != "flash" ONLY)
# --------------------------------------------------------------------------
def load_compose_rows(data_root: Path) -> tuple[list[dict], list[dict]]:
    """Load compose pairs, EXCLUDING the flash line (50 pairs: 40 train +
    10 val). Asserts the locked counts 11,190 train / 590 ID-Val."""
    csv_path = data_root / "compose_log_all.csv"
    train_rows, val_rows = [], []
    n_flash = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["line"] == "flash":
                n_flash += 1
                continue
            item = {
                "img": data_root / row["line"] / row["output_image"],
                "alpha": data_root / row["line"] / row["output_alpha"],
            }
            (train_rows if row["split"] == "train" else val_rows).append(item)
    log(f"compose: train={len(train_rows)} id_val={len(val_rows)} "
        f"flash_excluded={n_flash} root={data_root}")
    assert len(train_rows) == 11190, \
        f"compose train count wrong: {len(train_rows)} != 11190"
    assert len(val_rows) == 590, \
        f"compose ID-Val count wrong: {len(val_rows)} != 590"
    return train_rows, val_rows


def load_u1_sup_rows(u1_root: Path, manifest_name: str, seed: int,
                     val_frac: float, strict: bool = True) -> tuple[list[dict], list[dict]]:
    """Load the frozen Real-Train / Real-Val manifest.

    Manifest CSV columns: image,alpha,split (paths relative to u1_root).
    Raises FileNotFoundError with an explicit message if the manifest or
    any listed file is missing (fail fast: pseudo labels are a hard
    prerequisite for the formal run, produced by the 11-28 T4 job).
    """
    manifest_path = u1_root / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"U1-Sup manifest missing: {manifest_path} — pseudo labels "
            f"(BiRefNet-portrait 2-pass TTA + qc_alpha.py) have not been "
            f"produced yet (11-28 08:20-09:40 T4 job). Formal run refused.")
    train_rows, val_rows = [], []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_split = "split" in (reader.fieldnames or [])
        for row in reader:
            img_p = u1_root / row["image"]
            alpha_p = u1_root / row["alpha"]
            if not img_p.is_file():
                raise FileNotFoundError(f"U1-Sup image missing: {img_p}")
            if not alpha_p.is_file():
                raise FileNotFoundError(f"U1-Sup pseudo-label alpha missing: {alpha_p}")
            if has_split:
                split = row["split"]
            else:
                digest = hashlib.sha256(
                    f"{seed}:{row['image']}".encode("utf-8")).hexdigest()
                split = "val" if int(digest, 16) % 20 == 0 else "train"
            (train_rows if split == "train" else val_rows).append(
                {"img": img_p, "alpha": alpha_p})
    log(f"u1-sup: real_train={len(train_rows)} real_val={len(val_rows)} "
        f"manifest={manifest_path}")
    if strict:
        assert len(train_rows) + len(val_rows) == 1000, \
            f"U1-Sup total wrong: {len(train_rows) + len(val_rows)} != 1000"
    else:
        log("WARNING: U1-Sup total != 1000 (dry-run smoke manifest, check skipped)")
    return train_rows, val_rows


class PairDataset:
    """Image/alpha pairs. mode='train': random short-side 512-640 resize +
    random 512 crop + hflip. mode='val': short side 512, dims floored to
    multiples of 32, whole image (aligned with train_stage1.py / eval)."""

    def __init__(self, rows: list[dict], mode: str, image_size: int = 512):
        self.rows = rows
        self.mode = mode
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        from PIL import Image
        import numpy as np
        import torch

        r = self.rows[idx]
        img = Image.open(r["img"]).convert("RGB")
        alpha = Image.open(r["alpha"]).convert("L")
        w, h = img.size
        s = self.image_size

        if self.mode == "train":
            short = random.randint(s, 640)
            scale = short / min(w, h)
            nw, nh = max(s, round(w * scale)), max(s, round(h * scale))
            img = img.resize((nw, nh), Image.BILINEAR)
            alpha = alpha.resize((nw, nh), Image.BILINEAR)
            x0 = random.randint(0, nw - s)
            y0 = random.randint(0, nh - s)
            img = img.crop((x0, y0, x0 + s, y0 + s))
            alpha = alpha.crop((x0, y0, x0 + s, y0 + s))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                alpha = alpha.transpose(Image.FLIP_LEFT_RIGHT)
        else:  # val
            scale = s / min(w, h)
            nw = max(32, int(w * scale) // 32 * 32)
            nh = max(32, int(h * scale) // 32 * 32)
            img = img.resize((nw, nh), Image.BILINEAR)
            alpha = alpha.resize((nw, nh), Image.BILINEAR)

        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - 0.5) / 0.5  # official MODNet normalization: im/127.5 - 1
        y = torch.from_numpy(np.asarray(alpha, dtype=np.float32) / 255.0).unsqueeze(0)
        return x, y


def derive_trimap(alpha, kernel: int = 9):
    """Trimap from GT alpha: 1 fg / 0 bg / 0.5 in the dilated transition band."""
    import torch
    import torch.nn.functional as F

    band = F.max_pool2d(
        ((alpha > 0.0) & (alpha < 1.0)).float(), kernel, stride=1, padding=kernel // 2
    ) > 0
    trimap = torch.where(
        alpha >= 1.0,
        torch.ones_like(alpha),
        torch.where(alpha <= 0.0, torch.zeros_like(alpha), torch.full_like(alpha, 0.5)),
    )
    return torch.where(band, torch.full_like(alpha, 0.5), trimap)


# --------------------------------------------------------------------------
# Official MODNet losses (formulas from ZHKKKe/MODNet src/trainer.py,
# supervised_training_iter; computed in fp32) — identical to train_stage1.py
# --------------------------------------------------------------------------
def gaussian_blur_3x3(x):
    """Depthwise 3x3 Gaussian blur, sigma=0.8 — equivalent to the official
    GaussianBlurLayer(1, 3) used on the downsampled GT semantic map."""
    import torch
    import torch.nn.functional as F

    sigma = 0.3 * ((3 - 1) * 0.5 - 1) + 0.8  # official sigma formula = 0.8
    ax = torch.arange(3, dtype=torch.float32, device=x.device) - 1.0
    k1 = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    kernel = torch.outer(k1, k1).view(1, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel)


def modnet_losses(pred_semantic, pred_detail, pred_matte, image, trimap, gt_matte,
                  semantic_scale=10.0, detail_scale=10.0, matte_scale=1.0):
    import torch
    import torch.nn.functional as F

    pred_semantic = pred_semantic.float()
    pred_detail = pred_detail.float()
    pred_matte = pred_matte.float()
    image = image.float()
    gt_matte = gt_matte.float()

    boundaries = (trimap < 0.5) | (trimap > 0.5)

    # semantic loss: MSE vs blurred 1/16-downsampled GT
    gt_semantic = F.interpolate(gt_matte, scale_factor=1 / 16, mode="bilinear",
                                align_corners=False)
    gt_semantic = gaussian_blur_3x3(gt_semantic)
    semantic_loss = semantic_scale * torch.mean(F.mse_loss(pred_semantic, gt_semantic))

    # detail loss: L1 inside the trimap unknown band only
    pred_boundary_detail = torch.where(boundaries, trimap, pred_detail)
    gt_detail = torch.where(boundaries, trimap, gt_matte)
    detail_loss = detail_scale * torch.mean(F.l1_loss(pred_boundary_detail, gt_detail))

    # matte loss: L1 + compositional L1, boundary terms weighted 4x
    pred_boundary_matte = torch.where(boundaries, trimap, pred_matte)
    matte_l1 = F.l1_loss(pred_matte, gt_matte) + 4.0 * F.l1_loss(pred_boundary_matte, gt_matte)
    matte_comp = F.l1_loss(image * pred_matte, image * gt_matte) \
        + 4.0 * F.l1_loss(image * pred_boundary_matte, image * gt_matte)
    matte_loss = matte_scale * torch.mean(matte_l1 + matte_comp)

    return semantic_loss, detail_loss, matte_loss


# --------------------------------------------------------------------------
# Backbone BN freeze + differential-LR param groups + L2-SP
# --------------------------------------------------------------------------
def resolve_backbone(model):
    """lr_branch.backbone (== model.backbone, same object)."""
    if hasattr(model, "lr_branch") and hasattr(model.lr_branch, "backbone"):
        return model.lr_branch.backbone
    if hasattr(model, "backbone"):
        return model.backbone
    raise RuntimeError("cannot resolve lr_branch.backbone on MODNet model")


def freeze_backbone_bn(model) -> int:
    """Freeze BatchNorm inside lr_branch.backbone: eval mode +
    requires_grad=False. Returns the number of BN modules frozen."""
    import torch.nn as nn

    backbone = resolve_backbone(model)
    n = 0
    for m in backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            n += 1
    assert n > 0, "no BatchNorm2d found under lr_branch.backbone"
    log(f"frozen backbone BN: {n} BatchNorm2d modules "
        f"(eval mode, requires_grad=False)")
    return n


def reapply_backbone_bn_eval(model) -> None:
    """model.train() flips BN back to train mode; re-freeze after each call."""
    import torch.nn as nn

    backbone = resolve_backbone(model)
    for m in backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def split_param_groups(model, lr_backbone: float, lr_other: float):
    """Differential LR: backbone params (under lr_branch.backbone) at
    lr_backbone, everything else at lr_other. Frozen BN params (no grad)
    are excluded from the optimizer."""
    backbone = resolve_backbone(model)
    backbone_ids = {id(p) for p in backbone.parameters()}
    g_backbone, g_other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (g_backbone if id(p) in backbone_ids else g_other).append(p)
    assert g_backbone, "backbone param group is empty"
    assert g_other, "non-backbone param group is empty"
    log(f"param groups: backbone={len(g_backbone)} params lr={lr_backbone:.0e}, "
        f"other={len(g_other)} params lr={lr_other:.0e}")
    return [
        {"params": g_backbone, "lr": lr_backbone},
        {"params": g_other, "lr": lr_other},
    ]


def l2sp_penalty(model, init_state: dict, device) -> "torch.Tensor":
    """L2-SP: sum of squared deviations from the init (A) weights over all
    trainable params. init_state tensors live on `device`."""
    import torch

    total = None
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        diff = p - init_state[name]
        term = torch.sum(diff * diff)
        total = term if total is None else total + term
    return total if total is not None else torch.zeros((), device=device)


# --------------------------------------------------------------------------
# Checkpoint / Drive sync
# --------------------------------------------------------------------------
def sync_to_drive(local_path: Path, drive_dir: str) -> bool:
    if not drive_dir:
        return False
    d = Path(drive_dir)
    if not d.parent.exists():
        log(f"Drive dir parent {d.parent} not mounted; skip sync of {local_path.name}")
        return False
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_path, d / local_path.name)
    return True


def save_ckpt(path: Path, model, optimizer, scheduler, epoch: int,
              best_combined: float, extra: dict | None = None) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_combined_val_mse": best_combined,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Matte-GG stage-3 anti-forgetting retraining")
    ap.add_argument("--data-root", default=CONFIG["data_root"])
    ap.add_argument("--init-ckpt", default=CONFIG["init_ckpt"])
    ap.add_argument("--u1-sup-root", default=CONFIG["u1_sup_root"])
    ap.add_argument("--u1-sup-manifest", default=CONFIG["u1_sup_manifest"])
    ap.add_argument("--ckpt-dir", default=CONFIG["ckpt_dir"])
    ap.add_argument("--drive-ckpt-dir", default=CONFIG["drive_ckpt_dir"])
    ap.add_argument("--modnet-src", default=CONFIG["modnet_src"])
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    ap.add_argument("--image-size", type=int, default=CONFIG["image_size"])
    ap.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    ap.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    ap.add_argument("--steps-per-epoch", type=int, default=CONFIG["steps_per_epoch"])
    ap.add_argument("--lr-backbone", type=float, default=CONFIG["lr_backbone"])
    ap.add_argument("--lr-other", type=float, default=CONFIG["lr_other"])
    ap.add_argument("--eta-min", type=float, default=CONFIG["eta_min"])
    ap.add_argument("--l2sp-lambda", type=float, default=CONFIG["l2sp_lambda"])
    ap.add_argument("--forgetting-ratio", type=float, default=CONFIG["forgetting_ratio"])
    ap.add_argument("--num-workers", type=int, default=CONFIG["num_workers"])
    ap.add_argument("--resume", default="", help="path to last.ckpt to resume from")
    ap.add_argument("--dry-run", action="store_true",
                    help="anchor (limited val) + N train steps + 1 limited val pass")
    ap.add_argument("--dry-run-steps", type=int, default=20)
    ap.add_argument("--dry-run-val-limit", type=int, default=0,
                    help="0 = full val set in dry-run anchor/val")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop training after N optimizer steps (0 = no limit)")
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device} torch={torch.__version__} "
        f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else '-'}")

    repo_root = Path(__file__).resolve().parent.parent
    modnet_src = ensure_modnet_src(args.modnet_src, repo_root)
    sys.path.insert(0, str(modnet_src))
    from src.models.modnet import MODNet
    log(f"MODNet source: {modnet_src}")

    # ---- model + init from A (strip DataParallel `module.` prefix, assert clean)
    # epoch-17 weights are NEVER a stage-3 init source (absolute ban).
    model = MODNet(backbone_pretrained=False)
    raw = torch.load(args.init_ckpt, map_location="cpu")
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if isinstance(sd, dict) and any(k.startswith("module.") for k in sd):
        sd = {(k[len("module."):] if k.startswith("module.") else k): v
              for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert len(missing) == 0 and len(unexpected) == 0, \
        f"A ckpt load not clean: missing={missing[:5]} unexpected={unexpected[:5]}"
    log(f"A ckpt loaded clean (missing=0, unexpected=0, keys={len(sd)})")
    model.to(device)

    # ---- freeze backbone BN (before optimizer construction)
    n_bn = freeze_backbone_bn(model)

    # ---- L2-SP reference: init (A) weights, kept on device
    init_state = {k: v.detach().clone().float().to(device)
                  for k, v in model.state_dict().items()}

    # ---- data: compose (line != flash) + U1-Sup (fail fast if missing)
    data_root = Path(args.data_root)
    train_rows, val_rows = load_compose_rows(data_root)
    u1_enabled = bool(args.u1_sup_root)
    if u1_enabled:
        u1_train_rows, u1_val_rows = load_u1_sup_rows(
            Path(args.u1_sup_root), args.u1_sup_manifest, args.seed,
            CONFIG["u1_val_frac"], strict=not args.dry_run)
    else:
        if not args.dry_run:
            raise ValueError("--u1-sup-root '' is allowed ONLY in --dry-run mode; "
                             "the formal run requires U1-Sup pseudo labels.")
        log("WARNING: U1 stream DISABLED (dry-run only, compose-only smoke)")
        u1_train_rows, u1_val_rows = [], []

    def seed_worker(worker_id: int) -> None:
        s = args.seed + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    g = torch.Generator()
    g.manual_seed(args.seed)
    half = args.batch_size // 2
    assert args.batch_size % 2 == 0, "batch_size must be even (1:1 dual stream)"
    train_ds = PairDataset(train_rows, "train", args.image_size)
    val_ds = PairDataset(val_rows, "val", args.image_size)
    compose_loader = DataLoader(
        train_ds, batch_size=half, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=seed_worker, generator=g, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=min(4, args.num_workers), pin_memory=True,
    )
    if u1_enabled:
        u1_train_ds = PairDataset(u1_train_rows, "train", args.image_size)
        u1_val_ds = PairDataset(u1_val_rows, "val", args.image_size)
        u1_loader = DataLoader(
            u1_train_ds, batch_size=half, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            worker_init_fn=seed_worker, generator=g, drop_last=True,
        )
        u1_val_loader = DataLoader(
            u1_val_ds, batch_size=1, shuffle=False,
            num_workers=min(4, args.num_workers), pin_memory=True,
        )
    else:
        u1_loader = None
        u1_val_loader = None

    # ---- optimizer: differential LR; cosine over 12 epochs
    param_groups = split_param_groups(model, args.lr_backbone, args.lr_other)
    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_dir = Path(args.ckpt_dir)
    log_path = ckpt_dir / "train_log.jsonl"

    # ---- val: MSE + composite L1 (eval/evaluate.py protocol, torch impl.)
    # Val images use the stage-1 val resize (short side 512, multiples of 32);
    # metrics are computed on the resized pair, consistent within this run.
    COMP_BGS = [(255, 255, 255), (67, 142, 219), (255, 0, 0)]

    def run_val(loader, limit: int = 0) -> tuple[float, float, int]:
        model.eval()
        reapply_backbone_bn_eval(model)  # keep frozen BN in eval mode
        mses, l1s = [], []
        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                if limit and i >= limit:
                    break
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    _, _, pred = model(x, True)
                pred = pred.float()
                y = y.float()
                mses.append(F.mse_loss(pred, y).item())
                # composite L1 inside the edge band (kernel 21 dilation of
                # the strict 0<gt<1 region), 0-255 scale, 3-bg average
                band = F.max_pool2d(
                    ((y > 0.0) & (y < 1.0)).float(), 21, stride=1, padding=10) > 0
                if not bool(band.any()):
                    continue
                fg = (x.float() * 0.5 + 0.5) * 255.0  # back to 0-255 RGB
                comp = 0.0
                for bg in COMP_BGS:
                    bg_t = torch.tensor(bg, dtype=torch.float32,
                                        device=device).view(1, 3, 1, 1)
                    cp = pred * fg + (1.0 - pred) * bg_t
                    cg = y * fg + (1.0 - y) * bg_t
                    comp += torch.mean(torch.abs(cp - cg)[band.expand_as(cp)]).item()
                l1s.append(comp / 3.0)
        model.train()
        reapply_backbone_bn_eval(model)
        return (float(np.mean(mses)) if mses else float("nan"),
                float(np.mean(l1s)) if l1s else float("nan"),
                len(mses))

    def run_anchor(limit: int = 0) -> dict:
        """Step 0: Epoch-0 (A) dual-Val anchor, before any training step."""
        id_mse, id_l1, id_n = run_val(val_loader, limit=limit)
        if u1_enabled:
            real_mse, real_l1, real_n = run_val(u1_val_loader, limit=limit)
        else:
            real_mse, real_l1, real_n = float("nan"), float("nan"), 0
        anchor = {
            "epoch": 0, "anchor": "A (modnet_a.ckpt)",
            "id_val_mse": round(id_mse, 6), "id_val_l1": round(id_l1, 4),
            "real_val_mse": round(real_mse, 6), "real_val_l1": round(real_l1, 4),
            "id_val_n": id_n,
            "real_val_n": real_n,
        }
        log(f"ANCHOR epoch-0 (A): id_val_mse={id_mse:.6f} id_val_l1={id_l1:.4f} "
            f"real_val_mse={real_mse:.6f} real_val_l1={real_l1:.4f}")
        return anchor

    def train_step(x_c, y_c, x_u, y_u):
        """One optimizer step: 1:1 dual-stream batch (8 compose + 8 U1)."""
        x = torch.cat([x_c, x_u], dim=0) if x_u is not None else x_c
        y = torch.cat([y_c, y_u], dim=0) if y_u is not None else y_c
        trimap = derive_trimap(y)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            ps, pd_, pm = model(x, False)
        sl, dl, ml = modnet_losses(ps, pd_, pm, x, trimap, y,
                                   CONFIG["semantic_scale"], CONFIG["detail_scale"],
                                   CONFIG["matte_scale"])
        loss = sl + dl + ml
        l2sp = l2sp_penalty(model, init_state, device)
        loss = loss + args.l2sp_lambda * l2sp
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        return loss.item(), sl.item(), dl.item(), ml.item(), float(l2sp.item())

    def take_batch(loader, it, name: str):
        """Next batch from a cycling loader. A fresh iterator that is
        immediately exhausted (dataset smaller than one batch with
        drop_last=True) raises a clear error instead of a bare
        StopIteration."""
        try:
            return next(it), it
        except StopIteration:
            it = iter(loader)
            try:
                return next(it), it
            except StopIteration:
                raise RuntimeError(
                    f"{name} loader yields no batches: {len(loader.dataset)} rows "
                    f"with batch_size={loader.batch_size} and drop_last=True")

    # ------------------------------------------------------------------
    # Dry run: anchor (limited) + N steps + 1 limited val pass
    # ------------------------------------------------------------------
    if args.dry_run:
        model.train()
        reapply_backbone_bn_eval(model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        anchor = run_anchor(limit=args.dry_run_val_limit)
        comp_iter = iter(compose_loader)
        u1_iter = iter(u1_loader) if u1_enabled else None

        step_times, losses_seen = [], []
        done = False
        while not done:
            (x_c, y_c), comp_iter = take_batch(compose_loader, comp_iter, "compose")
            x_u = y_u = None
            if u1_enabled:
                (x_u, y_u), u1_iter = take_batch(u1_loader, u1_iter, "u1-sup")
            x_c, y_c = x_c.to(device, non_blocking=True), y_c.to(device, non_blocking=True)
            if x_u is not None:
                x_u, y_u = x_u.to(device, non_blocking=True), y_u.to(device, non_blocking=True)
            t0 = time.perf_counter()
            vals = train_step(x_c, y_c, x_u, y_u)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.perf_counter() - t0)
            losses_seen.append(vals)
            if len(step_times) >= args.dry_run_steps:
                done = True
        id_mse, id_l1, _ = run_val(val_loader, limit=args.dry_run_val_limit)
        if u1_enabled:
            real_mse, real_l1, _ = run_val(u1_val_loader, limit=args.dry_run_val_limit)
        else:
            real_mse, real_l1 = float("nan"), float("nan")
        vram_peak = (torch.cuda.max_memory_allocated() / 1024 ** 3) if device.type == "cuda" else 0.0
        body = step_times[1:] if len(step_times) > 1 else step_times
        result = {
            "dry_run": True,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "batch_size": args.batch_size,
            "u1_stream": "enabled" if u1_enabled else "disabled (dry-run only)",
            "frozen_backbone_bn": n_bn,
            "lr_backbone": args.lr_backbone,
            "lr_other": args.lr_other,
            "l2sp_lambda": args.l2sp_lambda,
            "steps": len(step_times),
            "sec_per_step_avg_all": round(float(np.mean(step_times)), 4),
            "sec_per_step_avg_steady": round(float(np.mean(body)), 4),
            "vram_peak_gb": round(vram_peak, 3),
            "anchor": anchor,
            "val_after_steps": {
                "id_val_mse": round(id_mse, 6), "id_val_l1": round(id_l1, 4),
                "real_val_mse": round(real_mse, 6), "real_val_l1": round(real_l1, 4),
            },
            "loss_first": [round(v, 4) for v in losses_seen[0]],
            "loss_last": [round(v, 4) for v in losses_seen[-1]],
        }
        probe_ok = False
        if args.drive_ckpt_dir and Path(args.drive_ckpt_dir).parent.exists():
            Path(args.drive_ckpt_dir).mkdir(parents=True, exist_ok=True)
            probe = Path(args.drive_ckpt_dir) / "dryrun_probe.txt"
            probe.write_text(json.dumps(result), encoding="utf-8")
            probe_ok = probe.exists()
        result["drive_write_ok"] = probe_ok
        log("DRYRUN_RESULT " + json.dumps(result))
        return 0

    # ------------------------------------------------------------------
    # Formal training: Step 0 anchor first, then 12 epochs x 600 steps
    # ------------------------------------------------------------------
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    anchor = run_anchor(limit=0)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(anchor) + "\n")
    (ckpt_dir / "anchor.json").write_text(
        json.dumps(anchor, indent=2), encoding="utf-8")
    log(f"anchor written as first log line: {log_path}")

    start_epoch, best_combined = 0, math.inf
    top3: list[tuple[float, int, str]] = []  # (combined_mse, epoch, filename)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_combined = ck["best_combined_val_mse"]
        log(f"resumed from {args.resume}: start_epoch={start_epoch} "
            f"best_combined={best_combined:.6f}")

    total_steps = 0
    fuse_triggered = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        reapply_backbone_bn_eval(model)
        t_epoch = time.time()
        run_loss, n_steps = 0.0, 0
        comp_iter = iter(compose_loader)
        u1_iter = iter(u1_loader) if u1_enabled else None
        for step in range(args.steps_per_epoch):
            (x_c, y_c), comp_iter = take_batch(compose_loader, comp_iter, "compose")
            x_u = y_u = None
            if u1_enabled:
                (x_u, y_u), u1_iter = take_batch(u1_loader, u1_iter, "u1-sup")
            x_c, y_c = x_c.to(device, non_blocking=True), y_c.to(device, non_blocking=True)
            if x_u is not None:
                x_u, y_u = x_u.to(device, non_blocking=True), y_u.to(device, non_blocking=True)
            vals = train_step(x_c, y_c, x_u, y_u)
            run_loss += vals[0]
            n_steps += 1
            total_steps += 1
            if n_steps % 100 == 0:
                log(f"epoch {epoch} step {n_steps}/{args.steps_per_epoch} "
                    f"loss={run_loss / n_steps:.4f} (sem {vals[1]:.4f} det {vals[2]:.4f} "
                    f"mat {vals[3]:.4f} l2sp {vals[4]:.4f})")
            if args.max_steps and total_steps >= args.max_steps:
                break
        scheduler.step()
        id_mse, id_l1, _ = run_val(val_loader)
        real_mse, real_l1, _ = run_val(u1_val_loader)
        combined = 0.5 * (id_mse + real_mse)
        improved = combined < best_combined
        if improved:
            best_combined = combined
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        last_p = ckpt_dir / "last.ckpt"
        save_ckpt(last_p, model, optimizer, scheduler, epoch, best_combined)
        sync_to_drive(last_p, args.drive_ckpt_dir)
        if improved:
            best_p = ckpt_dir / "best.ckpt"
            save_ckpt(best_p, model, optimizer, scheduler, epoch, best_combined)
            sync_to_drive(best_p, args.drive_ckpt_dir)
            top3.append((combined, epoch, f"top3_ep{epoch:02d}.ckpt"))
            top3.sort(key=lambda t: t[0])
            keep = top3[:3]
            for _, ep, fname in keep:
                p = ckpt_dir / fname
                if not p.exists():
                    save_ckpt(p, model, optimizer, scheduler, epoch, best_combined)
                    sync_to_drive(p, args.drive_ckpt_dir)
            for _, _, fname in top3[3:]:
                stale = ckpt_dir / fname
                if stale.exists():
                    stale.unlink()
            top3 = keep
            (ckpt_dir / "top3.json").write_text(
                json.dumps([{"combined_val_mse": round(c, 6), "epoch": e,
                             "file": fn} for c, e, fn in top3], indent=2),
                encoding="utf-8")
        rec = {"epoch": epoch + 1,
               "train_loss": round(run_loss / max(n_steps, 1), 4),
               "id_val_mse": round(id_mse, 6), "id_val_l1": round(id_l1, 4),
               "real_val_mse": round(real_mse, 6), "real_val_l1": round(real_l1, 4),
               "combined_val_mse": round(combined, 6),
               "best_combined_val_mse": round(best_combined, 6),
               "lr_backbone": optimizer.param_groups[0]["lr"],
               "lr_other": optimizer.param_groups[1]["lr"],
               "sec": round(time.time() - t_epoch, 1)}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"epoch {epoch + 1} done: {rec}")

        # Forgetting fuse (Neon D1): checked after Epoch 1 only.
        if epoch == 0:
            anchor_real = anchor["real_val_mse"]
            if real_mse > args.forgetting_ratio * anchor_real:
                fuse_rec = {
                    "forgetting_fuse_triggered": True,
                    "epoch": 1,
                    "real_val_mse": round(real_mse, 6),
                    "anchor_real_val_mse": anchor_real,
                    "ratio": round(real_mse / anchor_real, 4),
                    "limit_ratio": args.forgetting_ratio,
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(fuse_rec) + "\n")
                log(f"FORGETTING_FUSE_TRIGGERED: real_val_mse={real_mse:.6f} > "
                    f"{args.forgetting_ratio} x anchor {anchor_real:.6f} "
                    f"(ratio {real_mse / anchor_real:.3f}); STOPPING after epoch 1")
                fuse_triggered = True
                break
        if args.max_steps and total_steps >= args.max_steps:
            log(f"max-steps {args.max_steps} reached; stop")
            break

    if not fuse_triggered:
        ep12_p = ckpt_dir / "ep12.ckpt"
        save_ckpt(ep12_p, model, optimizer, scheduler, args.epochs - 1, best_combined)
        sync_to_drive(ep12_p, args.drive_ckpt_dir)
        log(f"ep12 checkpoint saved: {ep12_p}")

    log(f"training finished. best_combined_val_mse={best_combined:.6f} "
        f"fuse_triggered={fuse_triggered}")
    return 3 if fuse_triggered else 0


if __name__ == "__main__":
    sys.exit(main())
