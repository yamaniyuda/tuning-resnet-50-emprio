"""
Transformasi untuk deteksi objek. Beroperasi pada pasangan (image, target)
sehingga box ikut tertransformasi.

Catatan: Faster R-CNN dari torchvision sudah melakukan normalisasi (mean/std)
dan resize (min_size/max_size) secara internal. Jadi di sini kita cukup:
  - ubah PIL -> tensor float [0,1]
  - augmentasi geometris (flip) saat training
"""
from __future__ import annotations

import random

import torch
from torchvision.transforms import functional as F


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    """PIL Image -> FloatTensor [C,H,W] dengan rentang [0,1]."""

    def __call__(self, image, target):
        return F.to_tensor(image), target


class RandomHorizontalFlip:
    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            _, _, w = F.get_dimensions(image)
            image = F.hflip(image)
            if "boxes" in target and len(target["boxes"]):
                boxes = target["boxes"].clone()
                # x1,x2 -> w - x2, w - x1
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target["boxes"] = boxes
            if "masks" in target and len(target["masks"]):
                # mask ikut dibalik horizontal (sumbu lebar / terakhir)
                target["masks"] = target["masks"].flip(-1)
        return image, target


class RandomPhotometricDistort:
    """Augmentasi warna ringan (brightness/contrast/saturation)."""

    def __init__(self, prob: float = 0.3):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            image = F.adjust_brightness(image, 1.0 + random.uniform(-0.2, 0.2))
            image = F.adjust_contrast(image, 1.0 + random.uniform(-0.2, 0.2))
        return image, target


def build_transforms(train: bool) -> Compose:
    tfms = [ToTensor()]
    if train:
        tfms = [RandomPhotometricDistort(0.3), RandomHorizontalFlip(0.5), ToTensor()]
    return Compose(tfms)
