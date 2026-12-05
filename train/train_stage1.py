#!/usr/bin/env python3
"""Matte-GG Stage-1 supervised fine-tuning of MODNet (formal training script).

Implements Matte-GG task-book stage 1 + Neon ruling 2026-11-25 (item 1,
blocking item 1):

- Init from official MODNet weights A (photographic portrait matting ckpt);
  architecture unchanged (official ZHKKKe/MODNet source, unmodified).
- Official MODNet three losses, formulas copied from the official
  ``src/trainer.py::supervised_training_iter`` (semantic MSE on blurred
  1/16-downsampled GT, trimap-boundary detail L1, matte L1 + compositional
  L1), scales semantic=10 / detail=10 / matte=1, computed in fp32,
  grad_clip=1.0. Forward runs under AMP autocast; losses are computed on
  fp32 casts.
- Train input: short side randomly resized to 512-640, random 512x512 crop,
  horizontal flip. Val: short side 512, both sides floored to multiples of
  32, whole-image eval (aligned with eval/evaluate.py protocol).
- Adam lr=1e-4, CosineAnnealingLR(T_max=40, eta_min=1e-6), batch 16,
  40 epochs, early stop after 5 epochs without Val-MSE improvement,
  seed 42, DataLoader num_workers>=4 + pin_memory.
- Every epoch: last.ckpt saved locally; best.ckpt on Val-MSE improvement;
  both synced to the Drive checkpoint dir when it is available.

Data: compose-1183 package (compose_log_all.csv; 11,830 pairs,
train 11,230 / val 600). Trimap is derived from the GT alpha on the fly
(unknown band = dilated 0<alpha<1 region), because compose packages ship
alpha only; the loss formulas themselves are the official ones.

Dry run:  python train_stage1.py --dry-run
  runs --dry-run-steps (default 20) training steps at the formal batch size,
  then one Val pass, prints per-step time / peak VRAM and a DRYRUN_RESULT
  JSON line. No checkpoints are written in dry-run mode except a Drive
  write-probe file when the Drive dir is available.
"""

from __future__ import annotations

import argparse
import csv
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
    # local checkpoint dir (relative to cwd if not absolute)
    "ckpt_dir": "ckpts_stage1",
    # Google Drive checkpoint dir; synced every epoch when the parent mount
    # exists, skipped with a warning otherwise (never crashes training).
    "drive_ckpt_dir": "/content/drive/MyDrive/ggmatte/stage1",
    # official MODNet source tree (src/models/modnet.py); cloned if missing
    "modnet_src": "",
    # locked hyper-parameters (task book stage 1 + Neon 2026-11-25)
    "seed": 42,
    "image_size": 512,
    "batch_size": 16,
    "epochs": 40,
    "lr": 1e-4,
    "eta_min": 1e-6,
    "patience": 5,
    "num_workers": 4,
    "semantic_scale": 10.0,
    "detail_scale": 10.0,
    "matte_scale": 1.0,
    "grad_clip": 1.0,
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
# Dataset (compose-1183)
# --------------------------------------------------------------------------
def load_rows(data_root: Path) -> tuple[list[dict], list[dict]]:
    csv_path = data_root / "compose_log_all.csv"
    train_rows, val_rows = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            item = {
                "img": data_root / row["line"] / row["output_image"],
                "alpha": data_root / row["line"] / row["output_alpha"],
            }
            (train_rows if row["split"] == "train" else val_rows).append(item)
    return train_rows, val_rows


class ComposeDataset:
    """Compose-1183 pairs. mode='train': random short-side 512-640 resize +
    random 512 crop + hflip. mode='val': short side 512, dims floored to
    multiples of 32, whole image."""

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
        else:  # val, aligned with eval/evaluate.py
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
# supervised_training_iter; computed in fp32)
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
              best_val: float, bad_epochs: int) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_mse": best_val,
            "bad_epochs": bad_epochs,
        },
        path,
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Matte-GG stage-1 MODNet fine-tuning")
    ap.add_argument("--data-root", default=CONFIG["data_root"])
    ap.add_argument("--init-ckpt", default=CONFIG["init_ckpt"])
    ap.add_argument("--ckpt-dir", default=CONFIG["ckpt_dir"])
    ap.add_argument("--drive-ckpt-dir", default=CONFIG["drive_ckpt_dir"])
    ap.add_argument("--modnet-src", default=CONFIG["modnet_src"])
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    ap.add_argument("--image-size", type=int, default=CONFIG["image_size"])
    ap.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    ap.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    ap.add_argument("--lr", type=float, default=CONFIG["lr"])
    ap.add_argument("--eta-min", type=float, default=CONFIG["eta_min"])
    ap.add_argument("--patience", type=int, default=CONFIG["patience"])
    ap.add_argument("--num-workers", type=int, default=CONFIG["num_workers"])
    ap.add_argument("--resume", default="", help="path to last.ckpt to resume from")
    ap.add_argument("--dry-run", action="store_true",
                    help="20 train steps + 1 val pass, measure step time / VRAM")
    ap.add_argument("--dry-run-steps", type=int, default=20)
    ap.add_argument("--dry-run-val-limit", type=int, default=0,
                    help="0 = full val set in dry-run")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop training after N optimizer steps (0 = no limit)")
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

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
    model = MODNet(backbone_pretrained=False)
    raw = torch.load(args.init_ckpt, map_location="cpu")
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in raw.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert len(missing) == 0 and len(unexpected) == 0, \
        f"A ckpt load not clean: missing={missing[:5]} unexpected={unexpected[:5]}"
    log(f"A ckpt loaded clean (missing=0, unexpected=0, keys={len(sd)})")
    model.to(device)

    # ---- data
    data_root = Path(args.data_root)
    train_rows, val_rows = load_rows(data_root)
    log(f"data: train={len(train_rows)} val={len(val_rows)} root={data_root}")

    def seed_worker(worker_id: int) -> None:
        s = args.seed + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_ds = ComposeDataset(train_rows, "train", args.image_size)
    val_ds = ComposeDataset(val_rows, "val", args.image_size)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=True,
        worker_init_fn=seed_worker, generator=g, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=min(4, args.num_workers), pin_memory=True,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch, best_val, bad_epochs = 0, math.inf, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_val = ck["best_val_mse"]
        bad_epochs = ck["bad_epochs"]
        log(f"resumed from {args.resume}: start_epoch={start_epoch} best_val={best_val:.6f}")

    ckpt_dir = Path(args.ckpt_dir)
    log_path = ckpt_dir / "train_log.jsonl"

    def run_val(limit: int = 0) -> float:
        model.eval()
        mses = []
        with torch.no_grad():
            for i, (x, y) in enumerate(val_loader):
                if limit and i >= limit:
                    break
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    _, _, pred = model(x, True)
                mses.append(F.mse_loss(pred.float(), y.float()).item())
        model.train()
        return float(np.mean(mses)) if mses else float("nan")

    # ------------------------------------------------------------------
    if args.dry_run:
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        step_times = []
        losses_seen = []
        done = False
        for x, y in train_loader:
            if done:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            trimap = derive_trimap(y)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ps, pd_, pm = model(x, False)
            sl, dl, ml = modnet_losses(ps, pd_, pm, x, trimap, y,
                                       CONFIG["semantic_scale"], CONFIG["detail_scale"],
                                       CONFIG["matte_scale"])
            loss = sl + dl + ml
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.perf_counter() - t0)
            losses_seen.append((sl.item(), dl.item(), ml.item()))
            if len(step_times) >= args.dry_run_steps:
                done = True
        val_mse = run_val(limit=args.dry_run_val_limit)
        vram_peak = (torch.cuda.max_memory_allocated() / 1024 ** 3) if device.type == "cuda" else 0.0
        body = step_times[1:] if len(step_times) > 1 else step_times
        result = {
            "dry_run": True,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "batch_size": args.batch_size,
            "steps": len(step_times),
            "sec_per_step_avg_all": round(float(np.mean(step_times)), 4),
            "sec_per_step_avg_steady": round(float(np.mean(body)), 4),
            "vram_peak_gb": round(vram_peak, 3),
            "val_images": (args.dry_run_val_limit or len(val_rows)),
            "val_mse": round(val_mse, 6),
            "loss_first": [round(v, 4) for v in losses_seen[0]],
            "loss_last": [round(v, 4) for v in losses_seen[-1]],
        }
        # Drive write probe (dry-run writes no real ckpt, only verifies the path)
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
    # formal training
    total_steps = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t_epoch = time.time()
        run_loss, n_steps = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            trimap = derive_trimap(y)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ps, pd_, pm = model(x, False)
            sl, dl, ml = modnet_losses(ps, pd_, pm, x, trimap, y,
                                       CONFIG["semantic_scale"], CONFIG["detail_scale"],
                                       CONFIG["matte_scale"])
            loss = sl + dl + ml
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item()
            n_steps += 1
            total_steps += 1
            if n_steps % 100 == 0:
                log(f"epoch {epoch} step {n_steps}/{len(train_loader)} "
                    f"loss={run_loss / n_steps:.4f} (sem {sl.item():.4f} det {dl.item():.4f} "
                    f"mat {ml.item():.4f}) lr={optimizer.param_groups[0]['lr']:.2e}")
            if args.max_steps and total_steps >= args.max_steps:
                break
        scheduler.step()
        val_mse = run_val()
        improved = val_mse < best_val
        if improved:
            best_val, bad_epochs = val_mse, 0
        else:
            bad_epochs += 1
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        last_p = ckpt_dir / "last.ckpt"
        save_ckpt(last_p, model, optimizer, scheduler, epoch, best_val, bad_epochs)
        sync_to_drive(last_p, args.drive_ckpt_dir)
        if improved:
            best_p = ckpt_dir / "best.ckpt"
            save_ckpt(best_p, model, optimizer, scheduler, epoch, best_val, bad_epochs)
            sync_to_drive(best_p, args.drive_ckpt_dir)
        rec = {"epoch": epoch, "train_loss": round(run_loss / max(n_steps, 1), 4),
               "val_mse": round(val_mse, 6), "best_val_mse": round(best_val, 6),
               "bad_epochs": bad_epochs, "lr": optimizer.param_groups[0]["lr"],
               "sec": round(time.time() - t_epoch, 1)}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"epoch {epoch} done: {rec}")
        if bad_epochs >= args.patience:
            log(f"early stop: val MSE no improvement for {args.patience} epochs")
            break
        if args.max_steps and total_steps >= args.max_steps:
            log(f"max-steps {args.max_steps} reached; stop")
            break

    log(f"training finished. best_val_mse={best_val:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
