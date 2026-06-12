"""
DASHBOARD PREDIKSI — untuk tiap gambar embrio, hasilkan SATU panel berisi:
  (1) gambar + kontur deteksi (cell hijau, fragment oranye)
  (2) grafik jumlah objek per kelas
  (3) grafik keyakinan tiap deteksi (+ garis ambang)
  (4) "kartu keputusan": jumlah sel, tingkat fragmentasi, grade, keyakinan rata-rata

Tujuan: hasil prediksi bukan cuma gambar, tapi LANGSUNG mendukung keputusan.

Contoh:
    python predict_dashboard.py --image sample_val --weights checkpoints/best_maskrcnn.pth
    python predict_dashboard.py --image data/images/val/xxx.jpg --score-thresh 0.6
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import CONFIG
from src.model import build_model
from src.utils import draw_contours, draw_predictions

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CELL_GREEN = "#1fb81f"
FRAG_ORANGE = "#ff6a00"


def parse_args():
    p = argparse.ArgumentParser(description="Dashboard prediksi embrio")
    p.add_argument("--image", required=True, help="file gambar ATAU folder")
    p.add_argument("--weights", default=str(CONFIG.ckpt_dir / "best_maskrcnn.pth"))
    p.add_argument("--output", default=str(CONFIG.output_dir / "dashboard"))
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--mask-thresh", type=float, default=0.5)
    p.add_argument("--min-size", type=int, default=CONFIG.min_size)
    p.add_argument("--max-size", type=int, default=CONFIG.max_size)
    return p.parse_args()


def collect_images(path: Path):
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
    return [path]


def grade_fragmentasi(pct: float) -> tuple[str, str]:
    """Heuristik grade kualitas embrio dari % fragmentasi (skala klinis umum)."""
    if pct < 10:
        return "Ringan (Grade 1)", "#2a9d8f"
    if pct < 25:
        return "Sedang (Grade 2)", "#e9c46a"
    return "Berat (Grade 3)", "#e76f51"


def main():
    args = parse_args()
    cfg = CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.weights, map_location=device)
    class_names = ckpt.get("class_names", list(cfg.class_names))
    num_classes = len(class_names)

    model = build_model(num_classes=num_classes, pretrained=False,
                        min_size=args.min_size, max_size=args.max_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[i] Model: {args.weights} | kelas: {class_names} | device: {device.type}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(Path(args.image))
    if not images:
        print("[!] Tidak ada gambar.")
        return

    for img_path in images:
        image = Image.open(img_path).convert("RGB")
        tensor = F.to_tensor(image).to(device)
        with torch.no_grad():
            out = model([tensor])[0]

        keep = out["scores"] >= args.score_thresh
        boxes = out["boxes"][keep].cpu().numpy()
        labels = out["labels"][keep].cpu().numpy().astype(int)
        scores = out["scores"][keep].cpu().numpy()
        masks = out["masks"][keep].cpu().numpy() if "masks" in out else None

        # ----- gambar berkontur -----
        if masks is not None and len(masks):
            vis = draw_contours(image, masks, labels.tolist(), scores.tolist(),
                                class_names, mask_thresh=args.mask_thresh)
        else:
            vis = draw_predictions(image, boxes.tolist(), labels.tolist(),
                                   scores.tolist(), class_names, draw_circle=True)

        # ----- hitung metrik pendukung keputusan -----
        n_cell = int((labels == 1).sum())
        n_frag = int((labels == 2).sum())
        # luas tiap mask (piksel) untuk tingkat fragmentasi
        if masks is not None and len(masks):
            areas = np.array([(m[0] >= args.mask_thresh).sum() for m in masks], dtype=float)
        else:
            areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes], dtype=float)
        cell_area = float(areas[labels == 1].sum()) if len(areas) else 0.0
        frag_area = float(areas[labels == 2].sum()) if len(areas) else 0.0
        total_area = cell_area + frag_area
        frag_pct = (frag_area / total_area * 100.0) if total_area > 0 else 0.0
        grade, grade_col = grade_fragmentasi(frag_pct)
        avg_conf = float(scores.mean()) * 100 if len(scores) else 0.0

        # ============================ FIGURE ============================
        fig = plt.figure(figsize=(13.5, 8.0))
        gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 0.42],
                      width_ratios=[1.35, 1.35, 1.0], hspace=0.45, wspace=0.32)

        # (1) gambar prediksi — besar di kiri
        ax_img = fig.add_subplot(gs[0:2, 0:2])
        ax_img.imshow(vis)
        ax_img.set_title(f"Hasil deteksi — {img_path.name}", fontsize=12, fontweight="bold")
        ax_img.axis("off")
        # legenda warna
        ax_img.plot([], [], color=CELL_GREEN, lw=4, label="cell (sel)")
        ax_img.plot([], [], color=FRAG_ORANGE, lw=4, label="fragment")
        ax_img.legend(loc="lower right", fontsize=9, framealpha=0.85)

        # (2) jumlah objek per kelas
        ax_cnt = fig.add_subplot(gs[0, 2])
        bars = ax_cnt.bar(["cell", "fragment"], [n_cell, n_frag],
                          color=[CELL_GREEN, FRAG_ORANGE])
        ax_cnt.bar_label(bars, fontsize=12, fontweight="bold")
        ax_cnt.set_title("Jumlah objek terdeteksi", fontsize=10)
        ax_cnt.set_ylim(0, max(1, n_cell, n_frag) * 1.25)
        ax_cnt.spines[["top", "right"]].set_visible(False)

        # (3) keyakinan tiap deteksi (horizontal, urut)
        ax_conf = fig.add_subplot(gs[1, 2])
        if len(scores):
            order = np.argsort(scores)            # kecil->besar (bawah->atas)
            ys = np.arange(len(scores))
            cols = [CELL_GREEN if labels[i] == 1 else FRAG_ORANGE for i in order]
            ax_conf.barh(ys, scores[order], color=cols)
            ax_conf.axvline(args.score_thresh, color="k", ls="--", lw=1.2)
            ax_conf.text(args.score_thresh, len(scores) - 0.3,
                         f" ambang {args.score_thresh:g}", fontsize=7, va="top")
            ax_conf.set_yticks([])
            ax_conf.set_xlim(0, 1)
        ax_conf.set_title("Keyakinan tiap deteksi", fontsize=10)
        ax_conf.set_xlabel("skor", fontsize=8)
        ax_conf.spines[["top", "right"]].set_visible(False)

        # (4) kartu keputusan — teks metrik di bawah
        ax_card = fig.add_subplot(gs[2, 0:3])
        ax_card.axis("off")
        cards = [
            ("Jumlah sel (cell)", f"{n_cell}", CELL_GREEN),
            ("Jumlah fragment", f"{n_frag}", FRAG_ORANGE),
            ("Tingkat fragmentasi", f"{frag_pct:.1f}%", grade_col),
            ("Grade kualitas", grade, grade_col),
            ("Keyakinan rata-rata", f"{avg_conf:.0f}%", "#264653"),
        ]
        n = len(cards)
        for i, (label, val, col) in enumerate(cards):
            x0 = i / n
            ax_card.add_patch(plt.Rectangle((x0 + 0.005, 0.05), 1 / n - 0.01, 0.9,
                                            transform=ax_card.transAxes,
                                            facecolor=col, alpha=0.12,
                                            edgecolor=col, lw=1.5))
            ax_card.text(x0 + 1 / (2 * n), 0.66, val, transform=ax_card.transAxes,
                         ha="center", va="center", fontsize=15, fontweight="bold", color=col)
            ax_card.text(x0 + 1 / (2 * n), 0.24, label, transform=ax_card.transAxes,
                         ha="center", va="center", fontsize=9, color="#333")

        fig.suptitle("DASHBOARD PREDIKSI EMBRIO — gambar + grafik pendukung keputusan",
                     fontsize=13, fontweight="bold", y=0.99)

        dest = out_dir / f"dash_{img_path.stem}.png"
        fig.savefig(dest, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"[+] {img_path.name:38s} cell={n_cell} frag={n_frag} "
              f"fragmentasi={frag_pct:.1f}% ({grade})  -> {dest}")

    print(f"\n[OK] Dashboard tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
