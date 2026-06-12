"""
Pra-unduh bobot pretrained Mask R-CNN ResNet-50 FPN (COCO) ke cache torch hub,
supaya saat training tidak perlu mengunduh lagi.

Jalankan:  python download_model.py
"""
from __future__ import annotations

import torch
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)


def main():
    print("[i] Mengunduh / memuat bobot Mask R-CNN ResNet-50 FPN (COCO_V1)...")
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn(weights=weights)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] Bobot siap. Jumlah parameter: {n_params/1e6:.1f} juta")
    print(f"[i] Cache torch hub: {torch.hub.get_dir()}")
    print("[i] Backbone: ResNet-50 + FPN (pretrained pada COCO & ImageNet) + kepala mask.")


if __name__ == "__main__":
    main()
