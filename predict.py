"""
Inferensi: deteksi lingkaran embrio (cell) & fragment pada gambar memakai
checkpoint hasil training. Menggambar lingkaran + skor, menyimpan hasil, dan
mencetak jumlah deteksi.

Contoh:
    python predict.py --image path/ke/gambar.jpg
    python predict.py --image folder_gambar/ --score-thresh 0.5
    python predict.py --image data/images/val --weights checkpoints/best.pth --boxes
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as F

from config import CONFIG
from src.model import build_model
from src.utils import box_to_circle, draw_contours, draw_predictions

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description="Deteksi lingkaran embrio")
    p.add_argument("--image", required=True, help="file gambar ATAU folder gambar")
    p.add_argument("--weights", default=str(CONFIG.ckpt_dir / "best.pth"))
    p.add_argument("--output", default=str(CONFIG.output_dir))
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--min-size", type=int, default=CONFIG.min_size)
    p.add_argument("--max-size", type=int, default=CONFIG.max_size)
    p.add_argument("--mask-thresh", type=float, default=0.5, help="ambang biner mask")
    p.add_argument("--boxes", action="store_true", help="gambar kotak, bukan kontur")
    return p.parse_args()


def collect_images(path: Path):
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
    return [path]


def main():
    args = parse_args()
    cfg = CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.weights)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ada: {ckpt_path}. Latih dulu dengan train.py")
    ckpt = torch.load(ckpt_path, map_location=device)
    class_names = ckpt.get("class_names", list(cfg.class_names))
    num_classes = len(class_names)

    model = build_model(num_classes=num_classes, pretrained=False,
                        min_size=args.min_size, max_size=args.max_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[i] Model dimuat dari {ckpt_path} | kelas: {class_names} | device: {device.type}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(Path(args.image))
    if not images:
        print("[!] Tidak ada gambar ditemukan.")
        return

    for img_path in images:
        image = Image.open(img_path).convert("RGB")
        tensor = F.to_tensor(image).to(device)
        with torch.no_grad():
            out = model([tensor])[0]

        keep = out["scores"] >= args.score_thresh
        boxes = out["boxes"][keep].cpu().tolist()
        labels = out["labels"][keep].cpu().tolist()
        scores = out["scores"][keep].cpu().tolist()
        masks = out["masks"][keep].cpu().numpy() if "masks" in out else None

        # ringkasan hitung per kelas
        counts = {}
        for l in labels:
            name = class_names[l] if l < len(class_names) else str(l)
            counts[name] = counts.get(name, 0) + 1
        summary = ", ".join(f"{k}: {v}" for k, v in counts.items()) or "tidak ada"

        if args.boxes or masks is None:
            vis = draw_predictions(image, boxes, labels, scores, class_names,
                                   draw_circle=False)
        else:
            # KONTUR mengikuti bentuk sel (dari mask Mask R-CNN)
            vis = draw_contours(image, masks, labels, scores, class_names,
                                mask_thresh=args.mask_thresh)
        dest = out_dir / f"pred_{img_path.stem}.jpg"
        vis.save(dest)
        print(f"[+] {img_path.name:40s} -> {summary}  | disimpan: {dest}")

        # cetak koordinat lingkaran (cell) jika diminta detail
        for box, l, s in zip(boxes, labels, scores):
            if class_names[l] == "cell":
                cx, cy, r = box_to_circle(box)
                # baris ini bisa di-comment kalau terlalu verbose
                # print(f"      cell  center=({cx:.0f},{cy:.0f}) r={r:.0f} score={s:.2f}")

    print(f"\n[OK] Hasil disimpan di: {out_dir}")


if __name__ == "__main__":
    main()
