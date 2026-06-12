# -*- coding: utf-8 -*-
"""Rakit notebook Colab (.ipynb) yang berisi SELURUH kode proyek + alur train/predict.
Notebook ditulis ke doc/colab_emprio.ipynb. User cukup upload archive.zip lalu Run All."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "doc" / "colab_emprio.ipynb"

# File proyek yang ditanam ke notebook (ditulis ulang di Colab via write_text).
FILES = [
    "config.py",
    "src/__init__.py",
    "src/dataset.py",
    "src/transforms.py",
    "src/model.py",
    "src/engine.py",
    "src/utils.py",
    "prepare_data.py",
    "download_model.py",
    "train.py",
    "predict.py",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


cells = []

cells.append(md(
"""# 🔬 Tuning Mask R-CNN — Deteksi Kontur Sel Embrio (emprio)

Notebook ini berisi **seluruh kode proyek**. Anda cukup:
1. Pastikan runtime pakai **GPU**: menu *Runtime → Change runtime type → T4 GPU*.
2. Jalankan sel berurutan (atau *Runtime → Run all*).
3. Saat diminta, **upload `archive.zip`** (atau taruh di Google Drive).

GPU T4 Colab ~10x lebih cepat dari GPU laptop 4GB — full training ~1 jam.
Hasil: model `best.pth` + gambar prediksi **kontur** (mengikuti bentuk sel).
"""))

cells.append(md("## 1. Cek GPU"))
cells.append(code(
"""import torch, subprocess
print(subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
print("torch", torch.__version__, "| CUDA tersedia:", torch.cuda.is_available())
assert torch.cuda.is_available(), "Aktifkan GPU: Runtime > Change runtime type > T4 GPU"
"""))

cells.append(md("## 2. Tulis semua file kode proyek\nSel ini membuat `config.py`, `src/*.py`, `train.py`, dll di Colab."))
# Bangun satu sel berisi dict {path: isi} pakai repr (aman untuk kutip/baris baru).
parts = ["import pathlib\n", "files = {\n"]
for rel in FILES:
    content = (ROOT / rel).read_text(encoding="utf-8")
    parts.append(f"    {rel!r}: {content!r},\n")
parts.append("}\n")
parts.append("for p, c in files.items():\n")
parts.append("    fp = pathlib.Path(p); fp.parent.mkdir(parents=True, exist_ok=True)\n")
parts.append("    fp.write_text(c, encoding='utf-8')\n")
parts.append("print('OK, file proyek ditulis:', list(files))\n")
cells.append(code("".join(parts)))

cells.append(md(
"""## 3. Sediakan dataset (`archive.zip`)
Pilih salah satu:
- **Drive (disarankan untuk file besar):** upload `archive.zip` ke *MyDrive* dulu, sel di bawah akan mount & menyalin.
- **Upload langsung:** kalau tidak ada di Drive, akan muncul tombol upload."""))
cells.append(code(
"""import os, shutil
ZIP = "archive.zip"
if not os.path.exists(ZIP):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        cand = "/content/drive/MyDrive/archive.zip"
        if os.path.exists(cand):
            shutil.copy(cand, ZIP); print("[OK] disalin dari Drive:", cand)
    except Exception as e:
        print("(lewati Drive:", e, ")")
if not os.path.exists(ZIP):
    from google.colab import files as gfiles
    print("Pilih archive.zip untuk diupload (bisa lama untuk 127MB)...")
    up = gfiles.upload()
    for name in up:
        if name != ZIP: shutil.move(name, ZIP)
print("archive.zip ada:", os.path.exists(ZIP), "ukuran(MB):", round(os.path.getsize(ZIP)/1e6,1) if os.path.exists(ZIP) else 0)
"""))

cells.append(md("## 4. Siapkan data (ekstrak + simpan polygon segmentasi)"))
cells.append(code("!python prepare_data.py"))

cells.append(md("## 5. Pra-unduh bobot Mask R-CNN COCO (cepat di Colab)"))
cells.append(code("!python download_model.py"))

cells.append(md(
"""## 6. Training (Mask R-CNN) — setelan optimal T4
Gambar embrio padat (10-21 objek) bikin Mask R-CNN berat per-langkah, jadi kita:
- **`BATCH` besar** (T4 16GB sanggup) -> lebih sedikit iterasi.
- **`EVAL_EVERY=3`** -> evaluasi mAP (mahal) hanya tiap 3 epoch + epoch terakhir.

Perkiraan **~2-3 jam**. Mau lebih cepat? Turunkan `EPOCHS` ke 8.
Checkpoint terbaik otomatis ke `checkpoints/best.pth`."""))
cells.append(code(
"""EPOCHS     = 12   # 8-16 (turunkan kalau mau lebih cepat)
BATCH      = 8    # T4 16GB: 8 aman, 12 juga bisa
EVAL_EVERY = 3    # evaluasi mAP tiap 3 epoch (hemat banyak waktu)
!python train.py --epochs {EPOCHS} --batch-size {BATCH} --grad-accum 1 --num-workers 2 --eval-every {EVAL_EVERY}
"""))

cells.append(md("## 7. Prediksi + tampilkan KONTUR di beberapa gambar val"))
cells.append(code(
"""import glob, os
import matplotlib.pyplot as plt
from PIL import Image

# ambil 6 gambar val contoh
val = sorted(glob.glob("data/images/val/*.jpg"))[:6]
for v in val:
    os.system(f'python predict.py --image "{v}" --score-thresh 0.5')

preds = sorted(glob.glob("outputs/pred_*.jpg"))[:6]
plt.figure(figsize=(18, 12))
for i, p in enumerate(preds):
    plt.subplot(2, 3, i + 1); plt.imshow(Image.open(p)); plt.axis("off")
    plt.title(os.path.basename(p), fontsize=8)
plt.tight_layout(); plt.show()
print("hijau = cell, oranye = fragment")
"""))

cells.append(md("## 8. Unduh hasil (model + gambar prediksi)"))
cells.append(code(
"""import shutil
from google.colab import files as gfiles
shutil.make_archive("hasil_emprio", "zip", ".", "outputs")
shutil.copy("checkpoints/best.pth", "best_maskrcnn.pth")
print("Mengunduh best_maskrcnn.pth (~180MB) dan hasil_emprio.zip ...")
gfiles.download("best_maskrcnn.pth")
gfiles.download("hasil_emprio.zip")
"""))

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"[OK] Notebook ditulis: {OUT}  ({OUT.stat().st_size/1024:.0f} KB, {len(cells)} sel)")
