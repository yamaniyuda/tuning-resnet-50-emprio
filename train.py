"""
Fine-tune Faster R-CNN ResNet-50 FPN pada dataset embrio (emprio / CleavageEmbryov1.1)
untuk mendeteksi 'cell' (lingkaran embrio) & 'fragment'.

Contoh:
    python train.py                       # pakai default (config.py)
    python train.py --epochs 30 --batch-size 2 --min-size 512
    python train.py --batch-size 1 --min-size 400 --trainable-layers 2   # hemat VRAM
"""
from __future__ import annotations

# Atur alokator CUDA sebelum import torch (kurangi OOM karena fragmentasi).
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import dataclasses
import time
from pathlib import Path

import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from config import CONFIG
from src.dataset import CocoDetectionDataset
from src.engine import evaluate, train_one_epoch, warmup_lr_scheduler
from src.model import build_model
from src.transforms import build_transforms
from src.utils import collate_fn, save_checkpoint, set_seed


def parse_args():
    c = CONFIG
    p = argparse.ArgumentParser(description="Fine-tune Faster R-CNN ResNet-50 (embrio)")
    p.add_argument("--epochs", type=int, default=c.epochs)
    p.add_argument("--batch-size", type=int, default=c.batch_size)
    p.add_argument("--grad-accum", type=int, default=c.grad_accum_steps)
    p.add_argument("--lr", type=float, default=c.lr)
    p.add_argument("--num-workers", type=int, default=c.num_workers)
    p.add_argument("--min-size", type=int, default=c.min_size)
    p.add_argument("--max-size", type=int, default=c.max_size)
    p.add_argument("--trainable-layers", type=int, default=c.trainable_backbone_layers)
    p.add_argument("--no-amp", action="store_true", help="matikan mixed precision")
    p.add_argument("--no-pretrained", action="store_true", help="tanpa bobot COCO")
    p.add_argument("--resume", type=str, default="", help="path checkpoint untuk lanjut")
    p.add_argument("--eval-every", type=int, default=c.eval_every, help="evaluasi mAP tiap N epoch (mahal untuk Mask R-CNN)")
    p.add_argument("--save-every", type=int, default=c.save_every, help="simpan last.pth tiap N epoch")
    p.add_argument("--limit-train", type=int, default=0, help="batasi jumlah batch/epoch (untuk uji cepat)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = CONFIG
    cfg.ensure_dirs()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[i] Device: {name} ({vram:.1f} GB)  | AMP: {use_amp}")
    else:
        print("[!] CUDA tidak tersedia — training di CPU (lambat).")

    if not cfg.train_ann.exists():
        raise FileNotFoundError(
            f"Anotasi tidak ditemukan: {cfg.train_ann}\n"
            f"Jalankan dulu:  python prepare_data.py"
        )

    # ---------------- data ----------------
    train_ds = CocoDetectionDataset(cfg.train_images, cfg.train_ann, build_transforms(train=True))
    val_ds = CocoDetectionDataset(cfg.val_images, cfg.val_ann, build_transforms(train=False))
    print(f"[i] Train: {len(train_ds)} gambar | Val: {len(val_ds)} gambar | Kelas: {cfg.class_names}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"), persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"), persistent_workers=args.num_workers > 0,
    )

    # ---------------- model ----------------
    model = build_model(
        num_classes=cfg.num_classes,
        pretrained=not args.no_pretrained,
        trainable_backbone_layers=args.trainable_layers,
        min_size=args.min_size,
        max_size=args.max_size,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    lr_sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma)
    scaler = GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_map = -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_map = ckpt.get("metrics", {}).get("map_50", -1.0)
        print(f"[i] Resume dari {args.resume} (epoch {start_epoch})")

    cfg_dict = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else {}
    cfg_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg_dict.items()}

    # ---------------- loop ----------------
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        warmup = warmup_lr_scheduler(optimizer, cfg.warmup_iters) if epoch == 1 else None

        if args.limit_train:
            # uji cepat: bungkus loader agar berhenti setelah N batch
            from itertools import islice
            class _Limited:
                def __init__(self, dl, n): self.dl, self.n = dl, n
                def __iter__(self): return islice(iter(self.dl), self.n)
                def __len__(self): return min(self.n, len(self.dl))
            loader = _Limited(train_loader, args.limit_train)
        else:
            loader = train_loader

        train_loss = train_one_epoch(
            model, optimizer, loader, device, epoch, scaler,
            grad_accum=args.grad_accum, clip_grad=cfg.clip_grad_norm,
            use_amp=use_amp, warmup=warmup,
        )
        lr_sched.step()

        msg = f"[Epoch {epoch}/{args.epochs}] loss={train_loss:.4f}"

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, val_loader, device, cfg.num_classes, use_amp=use_amp)
            per_cls = ", ".join(
                f"{cfg.class_names[c]}={ap:.3f}" for c, ap in metrics["per_class_ap50"].items()
            )
            msg += (f" | mAP@.5={metrics['map_50']:.3f}"
                    f" mAP@.75={metrics['map_75']:.3f}"
                    f" mAP@[.5:.95]={metrics['map_50_95']:.3f}  ({per_cls})")

            if metrics["map_50"] > best_map:
                best_map = metrics["map_50"]
                save_checkpoint(cfg.ckpt_dir / "best.pth", model, optimizer, epoch,
                                metrics, cfg_dict, cfg.class_names)
                msg += "  [* best disimpan]"
        else:
            metrics = {}

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(cfg.ckpt_dir / "last.pth", model, optimizer, epoch,
                            metrics, cfg_dict, cfg.class_names)

        msg += f"  ({time.time() - t0:.0f}s)"
        print(msg)

    print(f"\n[OK] Selesai. mAP@.5 terbaik: {best_map:.3f}")
    print(f"[i] Checkpoint: {cfg.ckpt_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
