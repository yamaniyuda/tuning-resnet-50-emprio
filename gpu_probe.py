"""
Probe VRAM: cek apakah konfigurasi (batch_size, min_size) muat di GPU untuk
training Faster R-CNN. Menjalankan beberapa langkah training nyata (forward +
backward + step) dengan AMP, lalu melaporkan puncak pemakaian VRAM, atau OOM.

Jalankan:  python gpu_probe.py <batch> <min_size>
Exit code: 0 = muat, 2 = OOM, 1 = error lain.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset

from config import CONFIG
from src.dataset import CocoDetectionDataset
from src.model import build_model
from src.transforms import build_transforms
from src.utils import collate_fn

batch = int(sys.argv[1]) if len(sys.argv) > 1 else 2
min_size = int(sys.argv[2]) if len(sys.argv) > 2 else 512

cfg = CONFIG
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

ds = CocoDetectionDataset(cfg.train_images, cfg.train_ann, build_transforms(True))
ds = Subset(ds, list(range(max(4, batch * 3))))
loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=collate_fn)

# pretrained=False -> tidak perlu jaringan; pemakaian VRAM identik dgn pretrained
model = build_model(num_classes=cfg.num_classes, pretrained=False,
                    trainable_backbone_layers=cfg.trainable_backbone_layers,
                    min_size=min_size, max_size=cfg.max_size).to(dev)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                      lr=0.005, momentum=0.9, weight_decay=5e-4)
scaler = GradScaler("cuda", enabled=True)
model.train()

try:
    last = 0.0
    for imgs, tgts in loader:
        imgs = [im.to(dev, non_blocking=True) for im in imgs]
        tgts = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in tgts]
        with autocast("cuda"):
            ld = model(imgs, tgts)
            loss = sum(ld.values())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        last = loss.item()
    peak = torch.cuda.max_memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"OK   batch={batch} min_size={min_size}  peak={peak:.2f}GB / {total:.2f}GB  loss={last:.3f}")
    sys.exit(0)
except RuntimeError as e:
    if "out of memory" in str(e).lower():
        print(f"OOM  batch={batch} min_size={min_size}  -> tidak muat di 4GB")
        torch.cuda.empty_cache()
        sys.exit(2)
    print("ERROR:", e)
    sys.exit(1)
