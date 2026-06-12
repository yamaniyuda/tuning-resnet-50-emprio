# Pemahaman Menyeluruh — Cara Kode Ini Men-*tuning* Model

> Dokumen ini menjawab kebingungan paling sering:
> 1. **Kapan** file di folder `src/` itu dipanggil?
> 2. **Tuning** itu membongkar arsitektur dalam model, atau bukan?
> 3. **COCO** itu apa — cuma bisa untuk ResNet-50, atau bisa juga YOLO dll?
> 4. Kalau saya disuruh **menulis ulang dari nol**, alurnya gimana?

> 💡 **Cara baca:** semua diagram di bawah sudah berupa **gambar** — langsung muncul di
> VSCode (klik tombol *Open Preview* / `Ctrl+Shift+V`) atau di GitHub, tanpa plugin apa pun.

Baca berurutan dari atas. Banyak analogi sengaja dipakai biar nyantol.

---

## 0. Tiga istilah yang SERING ketukar (paling penting!)

Sebagian besar kebingungan datang dari mencampur 3 hal ini. Mereka **beda**:

| Istilah | Analogi | Contoh di proyek ini |
|---|---|---|
| **Arsitektur** | *Rangka / cetak biru otak* — susunan layer | Faster R-CNN ResNet-50 + FPN |
| **Bobot (weights)** | *Isi ingatan* otak — jutaan angka hasil belajar | file `.pth` (160 MB) |
| **Dataset** | *Buku pelajaran* yang dipakai belajar | COCO, dan dataset embrio kita |

Hubungannya:

![Hubungan Dataset, Arsitektur, dan Bobot](doc/img/01_istilah.png)

**Kesimpulan kunci:**
- **COCO bukan alat / bukan metode.** COCO = dataset (kumpulan 120rb foto berlabel).
- "Bobot pretrained COCO" = **isi ingatan** yang dihasilkan setelah arsitektur dilatih di COCO.
- Bobot **menempel ke satu arsitektur tertentu**. Bobot Faster R-CNN **tidak bisa** ditumpahkan ke YOLO — rangka otaknya beda, jumlah & bentuk angkanya beda. (Bahas lengkap di Bagian 4.)

---

## 1. Apa itu "tuning" sebenarnya? (Membongkar atau tidak?)

**Jawaban singkat: TIDAK membongkar arsitektur. Kita pakai rangka & ingatan yang sudah ada, ganti ujungnya saja, lalu lanjut belajar sebentar.**

Analogi paling pas:

> Bayangkan kita butuh **dokter spesialis embrio**.
> - **Training dari nol** = menyekolahkan bayi dari TK sampai jadi dokter (butuh jutaan foto, berminggu-minggu, GPU besar). ❌ Mahal.
> - **Fine-tuning (yang kita lakukan)** = **merekrut dokter umum berpengalaman** (sudah pintar lihat bentuk, tekstur, pola — itu hasil belajar di COCO), lalu beri **kursus singkat embrio**.
>   - Ingatan umumnya **dipertahankan** (tidak disuruh sekolah ulang).
>   - **Formulir diagnosisnya diganti**: yang lama punya 91 kotak centang (kelas COCO), kita ganti formulir baru yang cuma 3 kotak: *background, cell, fragment*.
>   - Lalu dia praktik di 1232 foto embrio sampai mahir.

Jadi "tuning" di sini = **3 tindakan**, bukan membongkar-rakit ulang:

![Tuning = bekukan + ganti kepala + latih ulang](doc/img/02_tiga_tindakan.png)

Tidak ada "embed baru" atau "bongkar arsitektur dalam". Yang berubah cuma:
- **satu layer terakhir diganti** (kepala klasifikasi), dan
- **angka-angka bobot digeser sedikit** lewat training.

---

## 2. Anatomi model — apa saja isi "otak" Faster R-CNN

Supaya paham bagian mana yang dibekukan/diganti, kenali dulu komponennya. Faster R-CNN itu **detektor 2 tahap**:

![Aliran data di dalam Faster R-CNN](doc/img/03_anatomi.png)

Cara baca: gambar → backbone bikin "ringkasan visual" → FPN ratakan skala → RPN nebak *di mana* ada objek → ROI heads memutuskan *itu objek apa* + *kotaknya persis di mana*.

**Kepala (box predictor)** = bagian paling ujung yang bilang "ini cell / fragment / bukan apa-apa". Inilah yang kita ganti.

---

## 3. Bagian mana yang DIBEKUKAN, DILATIH, DIGANTI?

Ini inti "tuning". Tiga perlakuan berbeda:

![Tiga perlakuan pada komponen model](doc/img/04_beku_latih_ganti.png)

**Kenapa begitu?**

| Perlakuan | Bagian | Alasan |
|---|---|---|
| ❄️ Beku | ResNet stage 1–2 | Fitur paling dasar (garis, tepi, tekstur) sama untuk semua gambar. Sudah bagus dari COCO/ImageNet. Membekukan = hemat VRAM + cegah overfitting. |
| 🔧 Latih ulang | stage 3–5, FPN, RPN, ROI box | Fitur tingkat tinggi & cara mengusulkan kotak perlu menyesuaikan: objek embrio **bulat**, beda dari objek COCO. |
| 🆕 Ganti baru | Box predictor | COCO punya 91 kelas, kita butuh 3. Bentuk layer beda → wajib bikin baru → bobotnya acak → harus dilatih dari nol. |

Angka `trainable_backbone_layers=3` di kode = "3 stage akhir ResNet boleh belajar, sisanya beku".

---

## 4. COCO itu apa, dan apakah cuma untuk ResNet-50? (YOLO gimana?)

**Pertanyaan Anda:** *"fungsi COCO memang bisa men-tuning ResNet-50 aja atau bisa ke model lain seperti YOLO? Apakah arsitektur dalamnya dibongkar?"*

Mari diluruskan pelan-pelan:

### a) COCO = dataset, bukan "fungsi tuning"
COCO (Common Objects in Context) = **±120.000 foto** berlabel 80 kategori benda sehari-hari. Siapa pun bisa melatih model apa pun di COCO. Hasil latihnya = "bobot pretrained COCO".

### b) Bobot COCO menempel ke ARSITEKTUR tertentu
Tiap arsitektur menghasilkan **file bobot sendiri** saat dilatih di COCO:

![Tiap arsitektur punya bobot COCO sendiri yang tidak saling tukar](doc/img/05_coco_arsitektur.png)

> **Bobot Faster R-CNN tidak bisa dimasukkan ke YOLO**, dan sebaliknya. Rangkanya beda, jumlah & ukuran angkanya beda — seperti memasukkan ingatan kucing ke otak burung. Tidak nyambung.

### c) TAPI konsep fine-tuning-nya sama untuk semua
YOLO juga **bisa di-fine-tune** dengan cara yang persis sama idenya: ambil bobot YOLO-COCO, ganti kepala ke jumlah kelas kita, latih ulang di data kita. Bedanya cuma:
- YOLO = detektor **1 tahap** (lebih cepat), Faster R-CNN = **2 tahap** (sering lebih teliti untuk objek kecil/padat).
- Kita pilih Faster R-CNN ResNet-50 karena ramah VRAM 4 GB & teliti untuk sel embrio yang banyak & berdempet.

### d) "Apakah arsitektur dalamnya dibongkar?"
**Tidak.** Baik di sini maupun di YOLO, kita **tidak** mengutak-atik isi arsitektur (tidak menambah/hapus layer konvolusi). Kita hanya:
1. memuat arsitektur + bobot apa adanya,
2. **menukar layer kepala paling ujung** (karena jumlah kelas beda),
3. melatih ulang.

Membongkar arsitektur dalam (mengganti backbone, menambah layer) itu hal lain namanya **modifikasi arsitektur** — bukan yang kita lakukan di proyek ini.

---

## 5. KAPAN tiap file `src/` dipanggil?

**Pertanyaan Anda:** *"kok ada file src itu, dipanggil saat kapan?"*

Kuncinya: file di `src/` itu **bukan program yang dijalankan sendiri**. Mereka **"suku cadang" (modul/library)** yang **di-`import`** lalu dipanggil oleh program utama (`train.py` / `predict.py`).

Analogi: `train.py` itu **koki**. File `src/` itu **alat dapur** (pisau, wajan, kompor). Koki memanggil alat saat dibutuhkan; pisau tidak masak sendiri.

Diagram urutan **kapan** tiap file dipanggil saat `python train.py` (angka = urutan kejadian):

![Urutan pemanggilan tiap file](doc/img/06_sequence.png)

Ringkas — **kapan dipanggil:**

| File `src/` | Dipanggil saat... | Berapa kali |
|---|---|---|
| `transforms.py` | menyiapkan loader, lalu tiap gambar diambil | tiap gambar |
| `dataset.py` | menyiapkan data, lalu tiap batch diminta | tiap batch |
| `model.py` | **sekali di awal** — merakit + ganti kepala | 1× |
| `engine.py` | tiap epoch (`train_one_epoch` + `evaluate`) | 20× + 20× |
| `utils.py` | gabung batch (tiap batch) & simpan checkpoint (tiap epoch) | sering |

---

## 6. Alur eksekusi lengkap `train.py`

![Flowchart eksekusi train.py dari awal sampai selesai](doc/img/07_alur_train.png)

---

## 7. Apa yang terjadi di SATU batch (inti "belajar")

Ini bagian di `engine.py:train_one_epoch` — diulang ratusan kali per epoch. Di sinilah bobot benar-benar bergeser:

![Siklus satu batch: forward, loss, backward, step](doc/img/08_satu_batch.png)

- **Loss** = ukuran "seberapa salah" prediksi model. Makin kecil makin bagus.
- **Gradien** = "ke arah mana tiap bobot harus digeser supaya loss turun".
- **`optimizer.step()`** = momen bobot benar-benar berubah. Inilah definisi fisik "model belajar".
- Di **epoch 1** ada **warmup**: LR (kecepatan belajar) dinaikkan pelan dari hampir 0, supaya kepala yang masih acak tidak langsung merusak ingatan COCO.

---

## 8. "Kalau saya disuruh menulis ULANG dari nol, alurnya gimana?"

Inilah resep mental-nya. Kalau paham 7 langkah ini, Anda bisa nulis ulang (bahkan untuk dataset/arsitektur lain):

![Tujuh langkah membangun pipeline fine-tuning](doc/img/09_nulis_ulang.png)

Versi kode super-ringkas (kerangka mental, bukan untuk dijalankan):

```python
# 3. RAKIT MODEL — bagian transfer learning (paling penting)
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1)  # muat ingatan COCO
in_features = model.roi_heads.box_predictor.cls_score.in_features                  # ukuran sambungan kepala
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=3)      # GANTI kepala ➜ 3 kelas

# 5. LOOP TRAINING — inti belajar
for epoch in range(EPOCHS):
    for images, targets in train_loader:        # data dari Dataset
        loss_dict = model(images, targets)      # forward — Faster R-CNN hitung loss sendiri
        loss = sum(loss_dict.values())
        loss.backward()                         # hitung gradien
        optimizer.step()                        # geser bobot (belajar)
        optimizer.zero_grad()
    map50 = evaluate(model, val_loader)         # ukur kualitas
    if map50 > best: save("best.pth")           # simpan yang terbaik
```

> Di proyek ini, **5 baris pertama** ada di [src/model.py](src/model.py), **loop** ada di [train.py](train.py) + [src/engine.py](src/engine.py). Versi asli cuma menambah: AMP (hemat VRAM), warmup, grad-accum, clip, dan mAP gaya COCO. Tapi **kerangkanya persis 7 langkah di atas.**

### Untuk ganti ke arsitektur lain (mis. YOLO)?
Hanya **langkah 3** yang berubah (muat model & cara ganti kepalanya beda per-library). Langkah 1, 2, 5, 6, 7 idenya sama. Itu sebabnya kalau paham kerangka ini, pindah arsitektur jadi gampang.

---

## 9. Ringkasan satu layar

![Peta pikiran seluruh konsep](doc/img/10_mindmap.png)

**Tiga kalimat penutup:**
1. **COCO** memberi model "ingatan awal"; kita **tidak membongkar otaknya**, hanya **mengganti formulir keputusan (kepala) dari 91 ➜ 3 kelas** dan **melatih ulang sebentar**.
2. File `src/` adalah **suku cadang** yang dipanggil `train.py` (koki) pada waktu tertentu — `model.py` sekali di awal, `engine.py` tiap epoch.
3. Konsep yang sama berlaku untuk **YOLO/arsitektur lain** — yang berubah cuma cara memuat model & mengganti kepalanya.

---

## Peta file & relasinya (pelengkap)

Bayangkan ada **3 lapis**: konfigurasi → komponen (`src/`) → program (root).

| File | Lapis | Satu kalimat |
|---|---|---|
| [config.py](config.py) | Konfigurasi | Semua setelan & path di satu tempat |
| [prepare_data.py](prepare_data.py) | Program | Bongkar `archive.zip` → folder `data/` rapi |
| [download_model.py](download_model.py) | Program | Pra-unduh bobot COCO ke cache |
| [src/dataset.py](src/dataset.py) | Komponen | Baca gambar + kotak dari JSON COCO |
| [src/transforms.py](src/transforms.py) | Komponen | Augmentasi (flip + warna), kotak ikut berubah |
| [src/model.py](src/model.py) | Komponen | **Rakit jaringan + ganti kepala = transfer learning** |
| [src/engine.py](src/engine.py) | Komponen | Loop belajar (`train_one_epoch`) + ukur mAP (`evaluate`) |
| [src/utils.py](src/utils.py) | Komponen | Bantu: batch, simpan checkpoint, gambar lingkaran |
| **[train.py](train.py)** | Program | **Konduktor — entry point tuning, rakit semua & jalankan loop** |
| [predict.py](predict.py) | Program | Pakai model hasil latih untuk deteksi gambar baru |

**Urutan menjalankan dari terminal:**
```powershell
python prepare_data.py      # 1. siapkan data
python download_model.py    # 2. unduh bobot COCO (opsional, biar tak nunggu saat training)
python train.py             # 3. ENTRY POINT — proses tuning
python predict.py --image data/images/val   # 4. pakai model hasil latih
```
