"""
Ekstrak archive.zip menjadi struktur rapi di folder data/ dan normalisasi
anotasi COCO (recompute area = w*h, buang box degenerate).

Struktur hasil:
    data/
      annotations/instances_train.json
      annotations/instances_val.json
      images/train/*.jpg
      images/val/*.jpg

Jalankan:  python prepare_data.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from config import CONFIG


def _find_members(names):
    """Cari path anotasi train/val dan prefix folder gambar di dalam zip."""
    ann_train = next((n for n in names if n.endswith("instances_train.json")), None)
    ann_val = next((n for n in names if n.endswith("instances_val.json")), None)
    if not ann_train or not ann_val:
        raise RuntimeError("Tidak menemukan instances_train.json / instances_val.json di dalam zip.")
    # Folder gambar: ".../images/train/" dan ".../images/val/"
    base = ann_train.rsplit("annotations/", 1)[0]   # ".../CleavageEmbryov1.1/"
    return ann_train, ann_val, base


def _normalize_coco(raw: dict) -> dict:
    """Recompute area, buang box degenerate, pastikan field konsisten."""
    kept = []
    for a in raw["annotations"]:
        x, y, w, h = a["bbox"]
        if w <= 1 or h <= 1:
            continue
        a = dict(a)
        a["area"] = float(w * h)
        a["iscrowd"] = int(a.get("iscrowd", 0))
        # PERTAHANKAN segmentation (polygon) -> dipakai Mask R-CNN untuk bikin mask kontur
        kept.append(a)
    raw["annotations"] = kept
    return raw


def main():
    cfg = CONFIG
    cfg.ensure_dirs()
    zip_path = Path(cfg.zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Tidak ada arsip dataset: {zip_path}")

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        ann_train, ann_val, base = _find_members(names)
        print(f"[i] Base dataset di dalam zip: {base}")

        # --- ekstrak & tulis gambar ---
        (cfg.train_images).mkdir(parents=True, exist_ok=True)
        (cfg.val_images).mkdir(parents=True, exist_ok=True)
        (cfg.train_ann.parent).mkdir(parents=True, exist_ok=True)

        n_train_img = n_val_img = 0
        for n in names:
            if n.endswith("/"):
                continue
            if n.startswith(base + "images/train/") and n.lower().endswith((".jpg", ".jpeg", ".png")):
                dest = cfg.train_images / Path(n).name
                with z.open(n) as src, open(dest, "wb") as out:
                    out.write(src.read())
                n_train_img += 1
            elif n.startswith(base + "images/val/") and n.lower().endswith((".jpg", ".jpeg", ".png")):
                dest = cfg.val_images / Path(n).name
                with z.open(n) as src, open(dest, "wb") as out:
                    out.write(src.read())
                n_val_img += 1
        print(f"[i] Gambar diekstrak  -> train: {n_train_img}, val: {n_val_img}")

        # --- normalisasi & tulis anotasi ---
        for member, dest in ((ann_train, cfg.train_ann), (ann_val, cfg.val_ann)):
            with z.open(member) as f:
                raw = json.load(f)
            raw = _normalize_coco(raw)
            with open(dest, "w", encoding="utf-8") as out:
                json.dump(raw, out)
            print(f"[i] Anotasi  {dest.name:24s} -> {len(raw['images'])} gambar, "
                  f"{len(raw['annotations'])} objek")

    print("\n[OK] Dataset siap di folder:", cfg.data_dir)


if __name__ == "__main__":
    main()
