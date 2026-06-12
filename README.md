# Tuning ResNet-50 — Deteksi Lingkaran Embrio (emprio)

Fine-tune **Faster R-CNN dengan backbone ResNet-50 + FPN** (pretrained COCO) untuk
**mendeteksi banyak lingkaran embrio** dalam satu gambar. Dataset: **CleavageEmbryov1.1**
(format COCO) di `archive.zip`.

- **Kelas:** `cell` (sel / lingkaran embrio) dan `fragment`
- **Data:** 1232 gambar train + 316 val, ~13.400 objek, gambar 800×800
- **Output:** untuk tiap gambar, kotak/lingkaran tiap sel + skor + jumlah deteksi

---

## 1. Persiapan environment

GPU Anda: **RTX 3050 4GB**, driver 566.07 → pakai CUDA 12.6.

```powershell
# PyTorch versi CUDA (WAJIB dari index PyTorch)
pip install torch==2.12.0+cu126 torchvision==0.27.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# dependensi lain
pip install numpy pillow tqdm
```

Cek GPU terdeteksi:
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Siapkan dataset (ekstrak + normalisasi anotasi)

```powershell
python prepare_data.py
```
Menghasilkan struktur rapi di `data/`:
```
data/
  annotations/instances_train.json
  annotations/instances_val.json
  images/train/*.jpg
  images/val/*.jpg
```

## 3. Pra-unduh bobot model (opsional, biar training tidak nunggu download)

```powershell
python download_model.py
```

## 4. Training (fine-tuning)

```powershell
# default (cocok untuk 4GB VRAM): batch 2, resolusi 512, mixed precision
python train.py

# lebih lama / akurat
python train.py --epochs 30
```

Checkpoint terbaik disimpan ke `checkpoints/best.pth` (berdasarkan **mAP@0.5** di val),
checkpoint terakhir ke `checkpoints/last.pth`.

### Kalau kena Out-Of-Memory (VRAM 4GB)
Coba turunkan beban memori bertahap:
```powershell
python train.py --batch-size 1 --grad-accum 4              # batch efektif tetap 4
python train.py --batch-size 1 --min-size 400 --max-size 640
python train.py --batch-size 1 --min-size 400 --trainable-layers 2
```
- `--grad-accum N` → batch efektif = `batch_size × N` tanpa nambah VRAM.
- `--trainable-layers` (0..5) → makin kecil makin hemat (lebih sedikit layer backbone dilatih).
- `--no-amp` mematikan mixed precision (jarang perlu).

## 5. Prediksi / inferensi

```powershell
# satu gambar
python predict.py --image data/images/val/NAMA_FILE.jpg

# satu folder, ambang skor 0.5
python predict.py --image data/images/val --score-thresh 0.5

# gambar kotak (bukan lingkaran)
python predict.py --image data/images/val/NAMA_FILE.jpg --boxes
```
Hasil (gambar dengan lingkaran + skor) disimpan di `outputs/`, dan jumlah
deteksi per kelas dicetak di terminal.

---

## Struktur proyek
```
config.py            # semua hyperparameter & path
prepare_data.py      # ekstrak archive.zip -> data/ + normalisasi COCO
download_model.py    # pra-unduh bobot Faster R-CNN ResNet-50 FPN
train.py             # loop fine-tuning (AMP, warmup, grad-accum, eval mAP)
predict.py           # inferensi + gambar lingkaran
requirements.txt
src/
  dataset.py         # loader COCO (tanpa pycocotools)
  transforms.py      # augmentasi deteksi
  model.py           # Faster R-CNN ResNet-50 FPN + ganti head
  engine.py          # train_one_epoch + evaluasi mAP (gaya COCO)
  utils.py           # collate, checkpoint, box->lingkaran, drawing
```

## Metode Fine-Tuning

### Metode inti: **Transfer Learning dengan Faster R-CNN ResNet-50 + FPN**

Bukan training dari nol — pakai bobot pretrained COCO, lalu disesuaikan untuk dataset embrio:

```
Pretrained Faster R-CNN (COCO, 91 kelas)
        ↓ ganti head klasifikasi
Faster R-CNN (3 kelas: background, cell, fragment)
        ↓ fine-tune di dataset embrio (1232 gambar)
Model deteksi embrio
```

**Arsitektur** (`src/model.py`):
- **Backbone:** ResNet-50 (pretrained ImageNet → pretrained COCO)
- **Neck:** FPN (Feature Pyramid Network) — agregasi fitur multi-skala
- **Detector:** Faster R-CNN dua tahap (RPN → ROI heads)
- **Modifikasi:** `FastRCNNPredictor` (head kelas+box) **diganti** agar output 3 kelas, bukan 91. Bobot lain tetap dari pretrained.

### Teknik fine-tuning yang dipakai

| # | Teknik | Lokasi | Fungsi |
|---|---|---|---|
| 1 | **Partial Backbone Freezing** | `src/model.py` (`trainable_backbone_layers=3`) | Hanya 3 stage akhir ResNet dilatih; 2 awal dibekukan → hemat VRAM, cegah overfitting |
| 2 | **Mixed Precision (AMP)** | `src/engine.py` (`autocast`, `GradScaler`) | Forward FP16 → hemat memori & lebih cepat. Scaler cegah underflow gradien |
| 3 | **Gradient Accumulation** | `src/engine.py` (`loss / grad_accum`) | Batch efektif = `batch × grad_accum` tanpa nambah VRAM |
| 4 | **Linear LR Warmup** | `src/engine.py:warmup_lr_scheduler` | 500 iter pertama LR naik linear → cegah head random merusak bobot pretrained |
| 5 | **Step LR Decay** | `train.py` (`StepLR`, step=8, γ=0.1) | LR turun 10× tiap 8 epoch — eksplor dulu, presisi belakangan |
| 6 | **Gradient Clipping** | `src/engine.py` (`clip_grad_norm_=5.0`) | Cegah exploding gradient merusak bobot pretrained |
| 7 | **SGD + Momentum + Weight Decay** | `train.py` (`lr=0.005, mom=0.9, wd=5e-4`) | Optimizer standar deteksi; weight decay = L2 regularization |
| 8 | **Augmentasi ringan** | `src/transforms.py` | Hanya `RandomHorizontalFlip(0.5)` + `RandomPhotometricDistort(0.3)` — embrio sensitif distorsi kuat |
| 9 | **Skip batch NaN/Inf** | `src/engine.py` (`math.isfinite`) | Jaga-jaga AMP overflow, training tidak crash |

### Yang terjadi per batch (`src/engine.py:train_one_epoch`)

```
1. Pindah images & targets ke GPU (non_blocking)
2. Forward dalam autocast (AMP):
     loss_dict = model(images, targets)
     → 4 loss: rpn_cls, rpn_box, roi_cls, roi_box
     loss = sum(loss_dict.values())
3. Skip batch kalau loss inf/nan
4. scaler.scale(loss / grad_accum).backward()
5. Tiap grad_accum step:
     a. scaler.unscale_(optimizer)
     b. clip_grad_norm_(parameters, 5.0)
     c. scaler.step(optimizer)     # update bobot
     d. scaler.update()             # sesuaikan AMP scale
     e. optimizer.zero_grad()
     f. warmup.step()               # hanya epoch 1
```

### Yang "di-tune" vs "dibekukan"

| Komponen | Status | Alasan |
|---|---|---|
| Backbone stage 1-2 (ResNet awal) | Dibekukan | Fitur umum (tepi, tekstur) sudah bagus dari ImageNet |
| Backbone stage 3-5 | Dilatih | Spesifik domain embrio |
| FPN | Dilatih | Sesuaikan agregasi multi-skala |
| RPN (Region Proposal Network) | Dilatih | Anchor untuk objek bulat ≠ COCO |
| ROI head (box regressor) | Dilatih | Refine prediksi box untuk embrio |
| **Box predictor (cls head)** | **Diganti & dilatih dari nol** | Output kelas berbeda (3 vs 91) |

### Evaluasi: **mAP gaya COCO** (`src/engine.py:evaluate`)

Pure-Python, tanpa pycocotools:
1. Kumpulkan semua prediksi + ground truth per kelas
2. Untuk tiap kelas & IoU threshold (0.50, 0.55, …, 0.95):
   - Urutkan prediksi by score, greedy match ke GT (1 GT = 1 match)
   - IoU ≥ threshold & belum match → TP, selain itu → FP
   - Bangun precision-recall curve
   - Hitung AP via **interpolasi 101-point** (`_ap_101`)
3. Output: `mAP@0.5`, `mAP@0.75`, `mAP@[.5:.95]` (rata-rata 10 threshold), serta AP per kelas pada IoU 0.5

Checkpoint terbaik dipilih berdasarkan **mAP@0.5** tertinggi di val set.

---

## Catatan teknis
- "Lingkaran" diturunkan dari bounding box: titik tengah = pusat box,
  radius = rata-rata setengah lebar & tinggi box. Cocok karena sel embrio
  berbentuk ~bulat. Lihat `box_to_circle()` di `src/utils.py`.
- Metrik **mAP** dihitung gaya COCO (interpolasi 101 titik) secara pure-Python,
  jadi **tidak perlu pycocotools** (yang sering susah di-build di Windows/Python 3.14).
- Mau segmentasi presisi (kontur sel, bukan kotak)? Bisa upgrade ke **Mask R-CNN**
  (`maskrcnn_resnet50_fpn`) — datanya sudah punya polygon segmentasi. Tapi lebih
  berat di VRAM; untuk 4GB, Faster R-CNN lebih aman.
```
