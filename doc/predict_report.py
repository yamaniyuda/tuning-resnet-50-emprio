"""
Membuat LAPORAN PREDIKSI berbentuk grafik dari model Mask R-CNN (best_maskrcnn.pth)
pada set VALIDASI (316 gambar). Menjalankan inferensi nyata, mencocokkan dengan
ground-truth, lalu menyimpan grafik (heatmap, confusion matrix, PR curve, dll)
ke doc/img/pred/ dan ringkasan angka ke doc/img/pred/summary.json.

Jalankan:  python doc/predict_report.py
           python doc/predict_report.py --weights checkpoints/best_maskrcnn.pth
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CONFIG
from src.dataset import CocoDetectionDataset
from src.engine import _ap_per_class, _box_iou
from src.model import build_model
from src.transforms import build_transforms

OUT = ROOT / "doc" / "img" / "pred"
OUT.mkdir(parents=True, exist_ok=True)

SCORE_OP = 0.5      # ambang operasi (dipakai untuk confusion matrix, hitung, IoU)
SCORE_MIN = 0.05    # ambang kumpul (dipakai untuk PR curve & histogram skor)
IOU_MATCH = 0.5
GRID = 64           # resolusi heatmap spasial


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(CONFIG.ckpt_dir / "best_maskrcnn.pth"))
    p.add_argument("--limit", type=int, default=0, help="batasi jumlah gambar (uji cepat)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.weights, map_location=device)
    class_names = ckpt.get("class_names", list(cfg.class_names))
    num_classes = len(class_names)
    cls_idx = list(range(1, num_classes))                     # 1=cell, 2=fragment
    names = {c: class_names[c] for c in cls_idx}

    model = build_model(num_classes=num_classes, pretrained=False,
                        min_size=cfg.min_size, max_size=cfg.max_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[i] Model: {args.weights} | kelas: {class_names} | device: {device.type}")

    ds = CocoDetectionDataset(cfg.val_images, cfg.val_ann, build_transforms(train=False))
    n_imgs = len(ds) if not args.limit else min(args.limit, len(ds))
    print(f"[i] Validasi: {n_imgs} gambar")

    # ---- akumulasi ----
    preds = {c: [] for c in cls_idx}           # (img_idx, score, box) utk PR/AP
    gts = {c: {} for c in cls_idx}             # img_idx -> [K,4]
    # heatmap center (normalisasi 0..1): pred (op-thresh) & gt
    hm_pred = {c: np.zeros((GRID, GRID)) for c in cls_idx}
    hm_gt = {c: np.zeros((GRID, GRID)) for c in cls_idx}
    # confusion matrix: baris=GT (cell,fragment,BG-FP), kolom=Pred (cell,fragment,BG-miss)
    K = len(cls_idx)
    conf = np.zeros((K + 1, K + 1), dtype=np.int64)   # idx K = background
    matched_ious = []                          # IoU deteksi yg cocok (op-thresh)
    score_tp, score_fp = [], []                # skor utk hist (>=SCORE_MIN)
    per_img_counts = []                         # (gt_cell, pred_cell, gt_frag, pred_frag)
    dets_per_img = []                           # jumlah deteksi (op-thresh) / gambar

    def to_grid(cx, cy):
        gx = min(GRID - 1, max(0, int(cx * GRID)))
        gy = min(GRID - 1, max(0, int(cy * GRID)))
        return gy, gx

    for idx in range(n_imgs):
        image, target = ds[idx]
        with torch.no_grad():
            try:
                out = model([image.to(device)])[0]
            except RuntimeError as e:               # fallback CPU jika OOM
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    out = model([image.cpu()])[0] if device.type == "cpu" else \
                          build_cpu_infer(model, image)
                else:
                    raise

        H, W = image.shape[-2], image.shape[-1]
        gb = target["boxes"].cpu().numpy()
        gl = target["labels"].cpu().numpy()
        pb = out["boxes"].cpu().numpy()
        pl = out["labels"].cpu().numpy()
        ps = out["scores"].cpu().numpy()

        # ground-truth per kelas + heatmap GT
        for c in cls_idx:
            sel = gl == c
            if sel.any():
                gts[c][idx] = gb[sel]
                for x1, y1, x2, y2 in gb[sel]:
                    gy, gx = to_grid(((x1 + x2) / 2) / W, ((y1 + y2) / 2) / H)
                    hm_gt[c][gy, gx] += 1

        # prediksi: simpan utk PR (>=SCORE_MIN)
        for b, l, s in zip(pb, pl, ps):
            l = int(l)
            if l in preds and s >= SCORE_MIN:
                preds[l].append((idx, float(s), b))

        # ---- operasi pada ambang 0.5: confusion, heatmap pred, IoU, hitung ----
        keep = ps >= SCORE_OP
        pbo, plo, pso = pb[keep], pl[keep], ps[keep]
        dets_per_img.append(len(pbo))
        for b, l in zip(pbo, plo):
            l = int(l)
            if l in hm_pred:
                cx, cy = (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H
                gy, gx = to_grid(cx, cy)
                hm_pred[l][gy, gx] += 1

        # confusion matrix + IoU (greedy match per gambar, semua kelas bersama)
        used_gt = np.zeros(len(gb), dtype=bool)
        order = np.argsort(-pso)
        for j in order:
            box = pbo[j]
            if len(gb) == 0:
                conf[K, _ci(int(plo[j]), cls_idx)] += 1     # FP (pred tanpa GT)
                continue
            ious = _box_iou(box[None, :], gb)[0]
            best = int(np.argmax(ious))
            if ious[best] >= IOU_MATCH and not used_gt[best]:
                used_gt[best] = True
                conf[_ci(int(gl[best]), cls_idx), _ci(int(plo[j]), cls_idx)] += 1
                matched_ious.append(float(ious[best]))
            else:
                conf[K, _ci(int(plo[j]), cls_idx)] += 1     # FP
        # GT yg tak terdeteksi -> missed (kolom background)
        for g in range(len(gb)):
            if not used_gt[g]:
                conf[_ci(int(gl[g]), cls_idx), K] += 1

        # skor TP/FP utk histogram (semua pred >=SCORE_MIN)
        used_gt2 = np.zeros(len(gb), dtype=bool)
        for j in np.argsort(-ps):
            if ps[j] < SCORE_MIN:
                continue
            box = pb[j]
            if len(gb) == 0:
                score_fp.append(float(ps[j])); continue
            ious = _box_iou(box[None, :], gb)[0]
            best = int(np.argmax(ious))
            if ious[best] >= IOU_MATCH and not used_gt2[best] and int(pl[j]) == int(gl[best]):
                used_gt2[best] = True
                score_tp.append(float(ps[j]))
            else:
                score_fp.append(float(ps[j]))

        # hitung per gambar
        per_img_counts.append((
            int((gl == 1).sum()), int((plo == 1).sum()),
            int((gl == 2).sum()), int((plo == 2).sum()),
        ))

        if (idx + 1) % 50 == 0:
            print(f"  ... {idx + 1}/{n_imgs}")

    # ------------------------------------------------------------------ metrik
    iou_thrs = np.arange(0.5, 1.0, 0.05)
    ap = {c: {} for c in cls_idx}
    for c in cls_idx:
        for t in iou_thrs:
            v = _ap_per_class(preds[c], gts[c], float(t))
            ap[c][round(float(t), 2)] = float(v) if v is not None else 0.0
    map50 = float(np.mean([ap[c][0.5] for c in cls_idx]))
    map75 = float(np.mean([ap[c][0.75] for c in cls_idx]))
    map5095 = float(np.mean([np.mean(list(ap[c].values())) for c in cls_idx]))

    summary = {
        "n_images": n_imgs,
        "weights": str(args.weights),
        "score_op": SCORE_OP, "iou_match": IOU_MATCH,
        "map_50": map50, "map_75": map75, "map_50_95": map5095,
        "ap50_per_class": {names[c]: ap[c][0.5] for c in cls_idx},
        "ap75_per_class": {names[c]: ap[c][0.75] for c in cls_idx},
        "confusion": conf.tolist(),
        "conf_labels": [names[c] for c in cls_idx] + ["background"],
        "n_matched": len(matched_ious),
        "mean_iou_matched": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "n_tp": len(score_tp), "n_fp": len(score_fp),
        "total_gt": {names[c]: int(sum(len(v) for v in gts[c].values())) for c in cls_idx},
        "total_pred_op": {names[c]: int(np.sum([conf[r, _ci(c, cls_idx)] for r in range(K + 1)]))
                          for c in cls_idx},
        "mean_dets_per_img": float(np.mean(dets_per_img)),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== RINGKASAN ===")
    print(json.dumps(summary, indent=2))

    # ============================================================ GRAFIK
    _plot_heatmaps(hm_pred, hm_gt, names)
    _plot_confusion(conf, summary["conf_labels"])
    _plot_pr(preds, gts, names)
    _plot_ap_bar(ap, names)
    _plot_score_hist(score_tp, score_fp)
    _plot_iou_hist(matched_ious)
    _plot_count_scatter(per_img_counts, names)
    _plot_dets_per_img(dets_per_img)
    _plot_count_bar(summary)
    print(f"\n[OK] Semua grafik tersimpan di {OUT}")


def _ci(label, cls_idx):
    """label kelas COCO (1,2,...) -> index kolom/baris confusion (0,1,...)."""
    return cls_idx.index(label)


def build_cpu_infer(model, image):
    model_cpu = model.to("cpu")
    with torch.no_grad():
        o = model_cpu([image.cpu()])[0]
    model.to("cuda")
    return o


# --------------------------------------------------------------------- plots
def _save(fig, name):
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [+] {name}")


def _plot_heatmaps(hm_pred, hm_gt, names):
    cls = list(names.keys())
    fig, axes = plt.subplots(2, len(cls), figsize=(5.2 * len(cls), 9.5))
    if len(cls) == 1:
        axes = axes.reshape(2, 1)
    rows = [("Prediksi (skor≥0.5)", hm_pred), ("Ground-Truth (label asli)", hm_gt)]
    for r, (title, hm) in enumerate(rows):
        for k, c in enumerate(cls):
            data = gaussian_filter(hm[c], sigma=1.4)
            ax = axes[r, k]
            im = ax.imshow(data, cmap="inferno", origin="upper", interpolation="bilinear")
            ax.set_title(f"{title}\n{names[c]}  (total titik={int(hm[c].sum())})", fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("HEATMAP SPASIAL — di mana objek terdeteksi pada bidang gambar 800×800\n"
                 "(kiri-atas gambar = pojok kiri-atas heatmap; makin terang = makin sering)",
                 fontsize=13, y=1.02)
    _save(fig, "01_heatmap_spasial.png")


def _plot_confusion(conf, labels):
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(conf, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f"pred\n{l}" for l in labels])
    ax.set_yticklabels([f"GT {l}" for l in labels])
    thr = conf.max() * 0.5 if conf.max() else 1
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax.text(j, i, str(conf[i, j]), ha="center", va="center",
                    color="white" if conf[i, j] > thr else "black", fontsize=12)
    ax.set_title("CONFUSION MATRIX deteksi (IoU≥0.5, skor≥0.5)\n"
                 "diagonal = benar; kolom 'background' = objek terlewat;\n"
                 "baris 'background' = deteksi palsu (false positive)", fontsize=11)
    ax.set_xlabel("Tebakan model"); ax.set_ylabel("Kebenaran (label)")
    _save(fig, "02_confusion_matrix.png")


def _plot_pr(preds, gts, names):
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for c in names:
        n_gt = sum(len(v) for v in gts[c].values())
        p = sorted(preds[c], key=lambda x: -x[1])
        if n_gt == 0 or not p:
            continue
        matched = {k: np.zeros(len(v), bool) for k, v in gts[c].items()}
        tp = np.zeros(len(p)); fp = np.zeros(len(p))
        for i, (im, _s, box) in enumerate(p):
            gb = gts[c].get(im)
            if gb is None or len(gb) == 0:
                fp[i] = 1; continue
            ious = _box_iou(np.array([box]), gb)[0]
            b = int(np.argmax(ious))
            if ious[b] >= 0.5 and not matched[im][b]:
                tp[i] = 1; matched[im][b] = True
            else:
                fp[i] = 1
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        recall = tpc / n_gt
        precision = tpc / np.clip(tpc + fpc, 1e-9, None)
        ax.plot(recall, precision, lw=2, label=f"{names[c]}")
    ax.set_xlabel("Recall (seberapa banyak objek tertangkap)")
    ax.set_ylabel("Precision (seberapa banyak tebakan yang benar)")
    ax.set_title("KURVA PRECISION–RECALL per kelas (IoU≥0.5)\nmakin ke kanan-atas = makin bagus")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
    _save(fig, "03_precision_recall.png")


def _plot_ap_bar(ap, names):
    cls = list(names.values())
    ap50 = [ap[c][0.5] for c in names]
    ap75 = [ap[c][0.75] for c in names]
    ap5095 = [np.mean(list(ap[c].values())) for c in names]
    x = np.arange(len(cls)); w = 0.26
    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - w, ap50, w, label="AP@.5", color="#2a9d8f")
    b2 = ax.bar(x, ap75, w, label="AP@.75", color="#e9c46a")
    b3 = ax.bar(x + w, ap5095, w, label="AP@[.5:.95]", color="#e76f51")
    for bars in (b1, b2, b3):
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(cls)
    ax.set_ylabel("Average Precision"); ax.set_ylim(0, 1.05)
    ax.set_title("AKURASI per kelas (Average Precision)\nmakin tinggi = makin akurat")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    _save(fig, "04_ap_per_kelas.png")


def _plot_score_hist(tp, fp):
    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 21)
    ax.hist(tp, bins=bins, alpha=0.7, label=f"Benar / TP ({len(tp)})", color="#2a9d8f")
    ax.hist(fp, bins=bins, alpha=0.7, label=f"Salah / FP ({len(fp)})", color="#e76f51")
    ax.axvline(0.5, color="k", ls="--", lw=1.2, label="ambang 0.5")
    ax.set_xlabel("Skor keyakinan model"); ax.set_ylabel("Jumlah deteksi")
    ax.set_title("DISTRIBUSI SKOR KEYAKINAN — benar vs salah\n"
                 "deteksi benar menumpuk di skor tinggi → model 'pede' saat benar")
    ax.legend()
    _save(fig, "05_distribusi_skor.png")


def _plot_iou_hist(ious):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(ious, bins=np.linspace(0.5, 1.0, 21), color="#264653", alpha=0.85)
    if ious:
        ax.axvline(np.mean(ious), color="#e76f51", ls="--", lw=2,
                   label=f"rata-rata IoU = {np.mean(ious):.3f}")
    ax.set_xlabel("IoU (seberapa pas kotak prediksi menempel ke objek asli)")
    ax.set_ylabel("Jumlah deteksi cocok")
    ax.set_title("KUALITAS LETAK KOTAK — distribusi IoU deteksi yang cocok\n"
                 "makin dekat 1.0 = kotak makin pas")
    ax.legend()
    _save(fig, "06_distribusi_iou.png")


def _plot_count_scatter(counts, names):
    counts = np.array(counts)  # cols: gt_cell, pred_cell, gt_frag, pred_frag
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    pairs = [("cell", counts[:, 0], counts[:, 1]), ("fragment", counts[:, 2], counts[:, 3])]
    for ax, (nm, g, p) in zip(axes, pairs):
        mx = max(1, g.max(), p.max())
        # jitter ringan agar titik tumpang tindih kelihatan
        ax.scatter(g, p, alpha=0.35, s=28, color="#2a9d8f", edgecolor="none")
        ax.plot([0, mx], [0, mx], "k--", lw=1, label="prediksi = sebenarnya (ideal)")
        ax.set_xlabel(f"jumlah {nm} sebenarnya / gambar")
        ax.set_ylabel(f"jumlah {nm} prediksi / gambar")
        ax.set_title(f"{nm}: prediksi vs sebenarnya")
        ax.set_xlim(-0.5, mx + 0.5); ax.set_ylim(-0.5, mx + 0.5)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("KETEPATAN JUMLAH per gambar — titik di garis = jumlah objek pas",
                 fontsize=12)
    _save(fig, "07_jumlah_prediksi_vs_asli.png")


def _plot_dets_per_img(dets):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(dets, bins=range(0, max(dets) + 2), color="#457b9d", alpha=0.85,
            align="left", rwidth=0.9)
    ax.axvline(np.mean(dets), color="#e76f51", ls="--", lw=2,
               label=f"rata-rata = {np.mean(dets):.1f} deteksi/gambar")
    ax.set_xlabel("jumlah deteksi (skor≥0.5) per gambar")
    ax.set_ylabel("jumlah gambar")
    ax.set_title("SEBARAN JUMLAH DETEKSI per gambar")
    ax.legend()
    _save(fig, "08_deteksi_per_gambar.png")


def _plot_count_bar(summary):
    names = list(summary["total_gt"].keys())
    gt = [summary["total_gt"][n] for n in names]
    pr = [summary["total_pred_op"][n] for n in names]
    x = np.arange(len(names)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 5))
    b1 = ax.bar(x - w / 2, gt, w, label="Sebenarnya (GT)", color="#264653")
    b2 = ax.bar(x + w / 2, pr, w, label="Prediksi (skor≥0.5)", color="#2a9d8f")
    ax.bar_label(b1, fontsize=10); ax.bar_label(b2, fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("total objek di seluruh set validasi")
    ax.set_title("TOTAL OBJEK: prediksi vs sebenarnya (316 gambar)")
    ax.legend()
    _save(fig, "09_total_objek.png")


if __name__ == "__main__":
    main()
