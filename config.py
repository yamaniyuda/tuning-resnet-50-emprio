"""
Konfigurasi terpusat untuk fine-tuning ResNet-50 (Faster R-CNN) pada dataset
embrio "emprio" / CleavageEmbryov1.1.

Ubah nilai di sini, atau override lewat argumen command-line di train.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Akar proyek (folder tempat file ini berada)
ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # ---------------------------------------------------------------- data
    zip_path: Path = ROOT / "archive.zip"          # arsip dataset mentah
    data_dir: Path = ROOT / "data"                 # hasil ekstraksi (rapi)
    train_images: Path = ROOT / "data" / "images" / "train"
    val_images: Path = ROOT / "data" / "images" / "val"
    train_ann: Path = ROOT / "data" / "annotations" / "instances_train.json"
    val_ann: Path = ROOT / "data" / "annotations" / "instances_val.json"

    # Nama kelas. Index 0 SELALU 'background' (wajib untuk Faster R-CNN).
    # COCO category_id: 1 -> cell (lingkaran embrio), 2 -> fragment.
    class_names: tuple = ("__background__", "cell", "fragment")

    # ---------------------------------------------------------------- model
    pretrained: bool = True            # pakai bobot COCO (backbone ResNet-50 pretrained)
    trainable_backbone_layers: int = 3 # 0..5 ; lebih kecil = hemat VRAM
    # Resolusi internal model. Gambar asli 800x800.
    # Untuk GPU 4GB pakai 512 (turunkan ke 400 kalau OOM).
    min_size: int = 512
    max_size: int = 800

    # ---------------------------------------------------------------- training
    epochs: int = 20
    batch_size: int = 2                # 4GB VRAM: 1-2
    grad_accum_steps: int = 2          # batch efektif = batch_size * grad_accum_steps
    num_workers: int = 4
    lr: float = 0.005                  # SGD
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_step_size: int = 8              # StepLR
    lr_gamma: float = 0.1
    warmup_iters: int = 500            # warmup linear di awal
    clip_grad_norm: float = 5.0
    amp: bool = True                   # mixed precision (hemat VRAM, lebih cepat)
    seed: int = 42

    # ---------------------------------------------------------------- output
    ckpt_dir: Path = ROOT / "checkpoints"
    output_dir: Path = ROOT / "outputs"
    save_every: int = 1                # simpan checkpoint tiap N epoch
    eval_every: int = 1                # evaluasi (mAP) tiap N epoch

    @property
    def num_classes(self) -> int:
        return len(self.class_names)   # termasuk background

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.ckpt_dir, self.output_dir):
            Path(d).mkdir(parents=True, exist_ok=True)


CONFIG = Config()
