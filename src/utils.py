"""Utilitas: collate, seeding, checkpoint, konversi box->lingkaran, dan menggambar."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def collate_fn(batch):
    """Detection: gambar & target berukuran beda, jadi dijadikan list (tuple)."""
    return tuple(zip(*batch))


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, epoch, metrics, config_dict, class_names):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "metrics": metrics,
            "config": config_dict,
            "class_names": list(class_names),
        },
        path,
    )


def box_to_circle(box):
    """Box (x1,y1,x2,y2) -> (cx, cy, radius). Radius = rata-rata setengah lebar/tinggi."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    radius = ((x2 - x1) + (y2 - y1)) / 4.0
    return cx, cy, radius


# Warna per kelas (index = label id)
_CLASS_COLORS = {
    1: (0, 220, 0),     # cell  -> hijau
    2: (255, 80, 0),    # fragment -> oranye
}


def draw_predictions(image, boxes, labels, scores, class_names, draw_circle=True):
    """Gambar lingkaran (atau box) + label + skor pada PIL image. Mengembalikan image."""
    image = image.copy()
    drawer = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for box, label, score in zip(boxes, labels, scores):
        label = int(label)
        color = _CLASS_COLORS.get(label, (0, 160, 255))
        name = class_names[label] if label < len(class_names) else str(label)

        if draw_circle:
            cx, cy, r = box_to_circle(box)
            drawer.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=3)
        else:
            x1, y1, x2, y2 = box
            drawer.rectangle([x1, y1, x2, y2], outline=color, width=2)

        x1, y1 = box[0], box[1]
        text = f"{name} {score:.2f}"
        drawer.text((x1 + 2, max(0, y1 - 14)), text, fill=color, font=font)

    return image


def draw_contours(image, masks, labels, scores, class_names, mask_thresh=0.5):
    """
    Gambar KONTUR mengikuti bentuk sel dari mask Mask R-CNN.

    image:  PIL.Image (RGB)
    masks:  np.array [K,1,H,W] atau [K,H,W] (float 0..1, ukuran = gambar asli)
    Mengembalikan PIL.Image baru.
    """
    img = np.array(image.convert("RGB"))[:, :, ::-1].copy()  # RGB -> BGR utk cv2
    for mask, label, score in zip(masks, labels, scores):
        label = int(label)
        color = _CLASS_COLORS.get(label, (0, 160, 255))      # RGB
        bgr = (int(color[2]), int(color[1]), int(color[0]))
        m = mask[0] if mask.ndim == 3 else mask
        binm = (m >= mask_thresh).astype(np.uint8)
        cnts, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cv2.drawContours(img, cnts, -1, bgr, 2)
        # label + skor di titik teratas kontur terbesar
        c = max(cnts, key=cv2.contourArea)
        top = c[c[:, :, 1].argmin()][0]
        name = class_names[label] if label < len(class_names) else str(label)
        cv2.putText(img, f"{name} {score:.2f}", (int(top[0]), max(12, int(top[1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1, cv2.LINE_AA)
    return Image.fromarray(img[:, :, ::-1])                   # BGR -> RGB PIL
