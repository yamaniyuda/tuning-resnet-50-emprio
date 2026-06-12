"""
Dataset COCO untuk deteksi objek — TANPA dependensi pycocotools.

Membaca file anotasi COCO (instances_*.json) langsung dan menghasilkan target
dalam format yang diharapkan torchvision detection:
    target = {
        "boxes":    FloatTensor[N,4]  (x1,y1,x2,y2),
        "labels":   Int64Tensor[N],
        "image_id": Int64Tensor[1],
        "area":     FloatTensor[N],
        "iscrowd":  Int64Tensor[N],
    }
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


def _polys_to_mask(segm, width, height) -> np.ndarray:
    """COCO polygon (list[list[x,y,...]]) -> binary mask uint8 [H,W]."""
    m = Image.new("L", (width, height), 0)
    drawer = ImageDraw.Draw(m)
    for poly in segm:
        if not isinstance(poly, list) or len(poly) < 6:
            continue  # butuh minimal 3 titik (6 angka)
        pts = list(zip(poly[0::2], poly[1::2]))
        drawer.polygon(pts, outline=1, fill=1)
    return np.asarray(m, dtype=np.uint8)


class CocoDetectionDataset(Dataset):
    def __init__(self, images_dir, ann_file, transforms=None):
        self.images_dir = Path(images_dir)
        self.transforms = transforms

        with open(ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        # index: image_id -> info gambar
        self.images = {img["id"]: img for img in coco["images"]}

        # index: image_id -> list anotasi
        self.img_to_anns = defaultdict(list)
        for ann in coco["annotations"]:
            self.img_to_anns[ann["image_id"]].append(ann)

        # hanya pakai gambar yang punya minimal satu anotasi valid
        self.ids = [i for i in self.images if len(self.img_to_anns.get(i, []))]
        self.ids.sort()

        # category_id COCO langsung dipakai sebagai label (1=cell, 2=fragment).
        # 0 dicadangkan untuk background oleh Faster R-CNN.
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        self.categories = cats

    def __len__(self) -> int:
        return len(self.ids)

    def _load_image(self, img_info) -> Image.Image:
        path = self.images_dir / img_info["file_name"]
        return Image.open(path).convert("RGB")

    def __getitem__(self, idx):
        image_id = self.ids[idx]
        img_info = self.images[image_id]
        image = self._load_image(img_info)
        W, H = image.size

        boxes, labels, areas, iscrowd, masks = [], [], [], [], []
        for ann in self.img_to_anns[image_id]:
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:           # buang box degenerate
                continue
            segm = ann.get("segmentation")
            if not isinstance(segm, list) or not segm:
                continue                    # butuh polygon untuk mask
            mask = _polys_to_mask(segm, W, H)
            if mask.max() == 0:
                continue                    # polygon kosong/invalid
            boxes.append([x, y, x + w, y + h])
            labels.append(int(ann["category_id"]))
            areas.append(float(w * h))
            iscrowd.append(int(ann.get("iscrowd", 0)))
            masks.append(mask)

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            areas_t = torch.as_tensor(areas, dtype=torch.float32)
            crowd_t = torch.as_tensor(iscrowd, dtype=torch.int64)
            masks_t = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            areas_t = torch.zeros((0,), dtype=torch.float32)
            crowd_t = torch.zeros((0,), dtype=torch.int64)
            masks_t = torch.zeros((0, H, W), dtype=torch.uint8)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,              # [N,H,W] uint8 -> dipakai Mask R-CNN
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas_t,
            "iscrowd": crowd_t,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target
