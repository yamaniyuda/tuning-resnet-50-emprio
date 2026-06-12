# Alasan Pemilihan Parameter Tuning — Emprio (Mask R-CNN ResNet-50)

> Dokumen ini menjawab satu pertanyaan untuk laporan:
> **"Kenapa setiap parameter di-set seperti itu? Apa alasan pemilihannya?"**
>
> Setiap parameter dijelaskan dengan: **(1) apa fungsinya** → **(2) analogi sederhana** → **(3) kenapa nilai ini dipilih** → **(4) efek kalau salah** → **(5) bukti dari training Anda**.
>
> Sumber nilai: [config.py](config.py). Sumber bukti angka: `train.log` & `train_mask.log`.

---

## 0. Konteks dulu (kenapa parameter ini "masuk akal")

Setiap pemilihan parameter di proyek ini ditarik dari **3 batasan nyata**:

| Batasan | Angka | Akibatnya ke parameter |
|---|---|---|
| **Dataset kecil** | 1232 gambar latih, 316 validasi, 2 kelas (`cell`, `fragment`) | Tidak boleh latih dari nol → **wajib pretrained**; epoch tidak perlu banyak; perlu **augmentasi** biar tidak hafalan |
| **GPU terbatas** | RTX 3050 **4GB** Laptop | Batch kecil, resolusi diturunkan, **AMP** wajib, sebagian backbone dibekukan |
| **Tugas** | Deteksi + kontur sel embrio (objek bulat, mirip-mirip) | Mask R-CNN (bukan cuma kotak); resolusi tidak boleh terlalu kecil |

> **Inti laporan:** parameter di sini **bukan diacak**, tapi kompromi antara *"akurasi setinggi mungkin"* vs *"muat di 4GB VRAM"* vs *"dataset cuma 1232 gambar"*.

---

## 1. Tabel ringkas semua parameter (untuk laporan)

| Parameter | Nilai | Kategori | Alasan singkat |
|---|---|---|---|
| `pretrained` | `True` (COCO_V1) | Model | Dataset kecil → pinjam "otak" yang sudah pintar |
| `trainable_backbone_layers` | `3` (dari 0–5) | Model | Kompromi: cukup adaptasi, tapi hemat VRAM & anti-overfit |
| `min_size` / `max_size` | `512` / `800` | Model | Sel embrio kecil butuh detail; 512 muat di 4GB |
| `epochs` | `20` | Training | Loss & mAP sudah datar (plateau) setelah ~14 epoch |
| `batch_size` | `2` | Training | Maksimum yang muat di 4GB VRAM |
| `grad_accum_steps` | `2` | Training | Batch *efektif* jadi 4 tanpa nambah VRAM |
| `lr` | `0.005` | Optimizer | Standar SGD Faster/Mask R-CNN untuk batch kecil |
| `momentum` | `0.9` | Optimizer | Nilai baku yang terbukti stabil |
| `weight_decay` | `5e-4` | Optimizer | Rem ringan supaya tidak overfit |
| `lr_step_size` / `lr_gamma` | `8` / `0.1` | Jadwal LR | Pelankan belajar di akhir biar "finishing" halus |
| `warmup_iters` | `500` | Jadwal LR | Cegah model "kaget" & meledak di awal |
| `clip_grad_norm` | `5.0` | Stabilitas | Sabuk pengaman dari gradien meledak (apalagi dengan AMP) |
| `amp` | `True` | Efisiensi | Hemat VRAM + lebih cepat (kunci agar muat 4GB) |
| Augmentasi | flip 0.5, warna 0.3 | Data | Variasi gratis → anti-hafalan pada dataset kecil |
| `seed` | `42` | Reproduksibilitas | Hasil bisa diulang sama persis |

---

## 2. Parameter MODEL — "otak siapa yang kita pakai"

### 2.1 `pretrained = True` (bobot COCO_V1)
- **Fungsi:** memulai training dari model yang **sudah dilatih** di dataset raksasa COCO (118 ribu gambar), bukan dari angka acak.
- **Analogi:** daripada melatih bayi dari nol mengenali bentuk, kita ambil **orang dewasa yang sudah bisa melihat** (sudah paham tepi, lingkaran, tekstur), lalu cukup **ajari istilah baru**: "yang ini namanya *cell*, yang ini *fragment*".
- **Kenapa dipilih:** dataset Anda cuma **1232 gambar** — terlalu sedikit untuk mengajari model 41 juta bobot dari nol. Transfer learning = jalan pintas yang wajib.
- **Efek kalau `False`:** training jauh lebih lama, butuh data jauh lebih banyak, dan akurasi akhir hampir pasti lebih rendah.
- **Bukti:** di epoch **1** mAP@.5 sudah **0.612** (`cell`=0.901). Tidak mungkin secepat itu kalau mulai dari acak — itu karena "otak COCO" sudah membawa pemahaman bentuk. Lihat [src/model.py:35](src/model.py#L35).

### 2.2 `trainable_backbone_layers = 3` (rentang 0–5)
- **Fungsi:** menentukan **berapa lapis** dari tulang punggung ResNet-50 yang **ikut dilatih ulang**. Sisanya **dibekukan** (bobotnya tidak berubah). `5` = semua dilatih, `0` = semua beku.
- **Analogi:** karyawan berpengalaman dipindah ke divisi baru. **Pengetahuan dasar (lihat tepi/warna) tidak perlu diajari ulang — dibekukan.** Yang perlu diasah cuma **3 lapis teratas** yang dekat dengan keputusan akhir, supaya nyambung dengan objek "sel embrio".
- **Kenapa dipilih `3`:** ini titik kompromi:
  - **Terlalu banyak (5):** boros VRAM (lebih banyak gradien disimpan) **dan** mudah overfit di dataset kecil.
  - **Terlalu sedikit (0–1):** model tidak cukup beradaptasi dari "objek COCO" ke "sel embrio" yang teksturnya berbeda.
  - `3` = adaptasi cukup, VRAM hemat, risiko overfit ditekan.
- **Efek kalau salah:** naikkan jika model kurang nangkap ciri khas embrio; turunkan jika OOM atau overfit. Lihat [src/model.py:40](src/model.py#L40).

### 2.3 `min_size = 512`, `max_size = 800`
- **Fungsi:** resolusi internal model. Gambar di-resize otomatis ke sisi pendek 512 px (maksimal 800 px) sebelum diproses.
- **Analogi:** kaca pembesar. Makin tinggi resolusi = makin jelas detail kecil, **tapi makin berat di memori**.
- **Kenapa dipilih:** gambar asli **800×800**. Idealnya pakai 800, tapi 800 **tidak muat di 4GB**. **512** adalah kompromi: masih cukup tajam untuk melihat `fragment` yang kecil, tapi muat di VRAM.
- **Efek kalau salah:**
  - Turunkan ke **400** kalau OOM (kualitas turun sedikit).
  - Naikkan ke **800** kalau pakai GPU besar (Colab T4/A100) — akurasi `fragment` biasanya naik.
- **Catatan:** komentar di kode sudah menulis "untuk GPU 4GB pakai 512, turunkan ke 400 kalau OOM". Lihat [config.py:34-37](config.py#L34-L37).

---

## 3. Parameter TRAINING — "seberapa banyak & sebesar apa per langkah"

### 3.1 `batch_size = 2` + `grad_accum_steps = 2` (→ batch efektif **4**)
- **Fungsi:** `batch_size` = berapa gambar diproses sekaligus per langkah. `grad_accum` = kumpulkan gradien dari beberapa langkah dulu, **baru** geser bobot.
- **Analogi:** mau angkat 4 galon air tapi tangan cuma kuat 2. Solusinya: **angkat 2, taruh, angkat 2 lagi, baru hitung totalnya**. Hasil akhirnya sama seperti angkat 4 sekaligus, tanpa perlu tangan lebih kuat.
- **Kenapa dipilih:** `batch_size=2` adalah **maksimum yang muat di 4GB**. Tapi batch terlalu kecil bikin gradien "berisik" (arah koreksi goyang). `grad_accum=2` menambal ini: **batch efektif = 2×2 = 4** → arah koreksi lebih halus, **tanpa biaya VRAM tambahan**.
- **Efek kalau salah:** batch terlalu kecil → training tidak stabil; terlalu besar → OOM. Kombinasi ini "menipu" VRAM. Lihat [config.py:41-42](config.py#L41-L42) dan implementasinya di [src/engine.py:50-58](src/engine.py#L50-L58).

### 3.2 `epochs = 20`
- **Fungsi:** berapa kali seluruh dataset (1232 gambar) dilihat ulang dari awal sampai akhir.
- **Analogi:** mengulang baca satu buku. Bacaan ke-1 banyak yang belum nyantol; ke-14 sudah paham; baca ke-50 cuma buang waktu (bahkan bisa "hafal mati" = overfit).
- **Kenapa dipilih `20`:** dari log, akurasi **berhenti naik (plateau)** sekitar epoch 14. 20 epoch = sedikit cadangan setelah plateau, tapi tidak berlebihan.
- **Bukti (angka asli `train.log`):**

  | Epoch | loss | mAP@.5 | fragment |
  |---|---|---|---|
  | 1 | 1.00 | 0.612 | 0.324 |
  | 5 | 0.43 | 0.785 | 0.665 |
  | 9 | 0.33 | 0.809 | 0.720 |
  | **14 ⭐** | 0.30 | **0.811 (terbaik)** | 0.725 |
  | 20 | 0.29 | 0.808 | 0.718 |

  Lihat: dari epoch 14 ke 20, mAP **tidak naik lagi** (malah turun tipis). Artinya 20 epoch **sudah cukup** — lebih dari itu hanya buang waktu/listrik.

### 3.3 `num_workers = 4`
- **Fungsi:** berapa proses paralel yang menyiapkan data (baca gambar, augmentasi) sambil GPU sibuk menghitung.
- **Analogi:** 4 asisten dapur menyiapkan bahan, supaya **koki (GPU) tidak nganggur menunggu**.
- **Kenapa dipilih `4`:** angka aman untuk laptop. Terlalu besar = boros RAM/CPU; `0` = GPU sering menunggu data (lambat). Lihat [config.py:43](config.py#L43).

---

## 4. Parameter OPTIMIZER — "ke arah mana & seberapa besar bobot digeser"

> Optimizer yang dipakai: **SGD** (Stochastic Gradient Descent) + momentum. Ini pilihan standar resmi torchvision untuk Faster/Mask R-CNN — terbukti stabil dan tidak rakus memori (beda dengan Adam yang nyimpan ekstra state per bobot, boros di GPU 4GB).

### 4.1 `lr = 0.005` (learning rate)
- **Fungsi:** **seberapa besar** tiap bobot digeser di setiap langkah koreksi. Rumusnya: `bobot_baru = bobot_lama − (lr × gradien)`.
- **Analogi keran air:** lr = **seberapa banyak Anda memutar keran** tiap kali. Putar kebanyakan → kelewatan dari suhu pas (loss meledak). Putar terlalu sedikit → lama sekali pasnya.
- **Kenapa dipilih `0.005`:** ini **nilai rujukan resmi** Faster/Mask R-CNN (paper & torchvision pakai `0.02` untuk batch 16; untuk batch kecil di-skala turun → ~0.005). Cocok dengan batch efektif 4 di sini.
- **Efek kalau salah:** terlalu besar → loss jadi `NaN`/meledak; terlalu kecil → training lambat & nyangkut. Lihat [config.py:44](config.py#L44).

### 4.2 `momentum = 0.9`
- **Fungsi:** menjaga "arah" koreksi dari langkah sebelumnya supaya tidak gampang goyang.
- **Analogi:** bola menggelinding menuruni bukit — **momentum** membuatnya tetap melaju mulus melewati lubang-lubang kecil, tidak berhenti/zigzag di tiap kerikil.
- **Kenapa dipilih `0.9`:** nilai baku universal di hampir semua training SGD — sudah terbukti mempercepat & menstabilkan. Tidak ada alasan mengubahnya. Lihat [config.py:45](config.py#L45).

### 4.3 `weight_decay = 5e-4`
- **Fungsi:** **rem ringan** yang menahan bobot agar tidak membesar liar (regularisasi L2).
- **Analogi:** pita karet yang menarik bobot pelan-pelan ke arah nol, supaya model **tidak menghafal** detail acak di data latih.
- **Kenapa dipilih `5e-4`:** nilai standar Faster/Mask R-CNN. Penting di sini karena **dataset kecil = rawan overfit**, jadi sedikit rem itu sehat. Lihat [config.py:46](config.py#L46).

---

## 5. Parameter JADWAL LEARNING RATE — "memperhalus belajar dari waktu ke waktu"

### 5.1 `warmup_iters = 500` (pemanasan di awal)
- **Fungsi:** di **500 langkah pertama**, lr dinaikkan **pelan-pelan** dari hampir nol menuju `0.005`, bukan langsung penuh.
- **Analogi:** mobil di pagi hari **dipanaskan dulu** sebelum digas. Atau: kepala model yang baru (masih acak) jangan langsung dihantam koreksi besar — nanti "kaget" dan rusak.
- **Kenapa dipilih:** kepala box & mask **baru diganti** dan masih acak (lihat [src/model.py:47-52](src/model.py#L47-L52)). Tanpa warmup, langkah besar di awal sering bikin loss meledak jadi `NaN`.
- **Bukti:** di `train_mask.log` terlihat lr mulai dari `1.5e-05` lalu **naik bertahap** — itulah warmup bekerja. Implementasi di [src/engine.py:18-25](src/engine.py#L18-L25).
- **Catatan jujur (untuk laporan):** log memunculkan warning urutan `scheduler.step()` vs `optimizer.step()`. Dampaknya hanya pada **satu nilai lr pertama**, tidak mempengaruhi hasil akhir — tapi layak dicatat sebagai perbaikan kecil ke depan.

### 5.2 `lr_step_size = 8`, `lr_gamma = 0.1` (StepLR)
- **Fungsi:** **setiap 8 epoch, lr dikalikan 0.1** (jadi 1/10-nya). Jadi: epoch 1–8 lr=0.005, epoch 9–16 lr=0.0005, epoch 17–20 lr=0.00005.
- **Analogi:** menyetel keran — **di awal putar besar** (cepat mendekat suhu pas), **mendekati pas, putar makin halus** biar tidak kelewatan. Kalau sampai akhir tetap putar besar, suhu akan terus goyang di sekitar target, tak pernah benar-benar pas.
- **Kenapa dipilih:** ini pola "step decay" klasik. `step=8` dipilih agar penurunan pertama jatuh **tepat saat model mulai plateau** (sekitar epoch 9), supaya fase akhir jadi "finishing halus".
- **Bukti:** lihat tabel epoch — loss turun tajam epoch 1→8, lalu **menghalus** epoch 9→20 (0.33 → 0.29). Penurunan lr-lah yang membuat fase akhir mulus, bukan loncat-loncat. Lihat [config.py:47-48](config.py#L47-L48).

---

## 6. Parameter STABILITAS & EFISIENSI — "biar muat 4GB dan tidak meledak"

### 6.1 `amp = True` (Automatic Mixed Precision)
- **Fungsi:** sebagian hitungan pakai presisi 16-bit (bukan 32-bit), bukan dua-duanya 32-bit.
- **Analogi:** mencatat angka pakai **2 desimal, bukan 8 desimal**, di bagian yang tidak butuh presisi tinggi. Catatan jadi **separuh ukuran** dan ditulis lebih cepat, tapi hasil akhir tetap akurat.
- **Kenapa dipilih `True`:** ini **kunci utama** agar Mask R-CNN muat di 4GB **dan** lebih cepat. Tanpa AMP, hampir pasti OOM.
- **Pengaman:** ada cek `if not math.isfinite(loss)` untuk **melewati batch** yang menghasilkan `inf/NaN` (efek samping langka AMP). Lihat [src/engine.py:44-48](src/engine.py#L44-L48) dan [config.py:51](config.py#L51).

### 6.2 `clip_grad_norm = 5.0`
- **Fungsi:** kalau total "dorongan" gradien melebihi 5.0, **dipotong** ke 5.0.
- **Analogi:** **sabuk pengaman / pembatas kecepatan**. Sesekali ada batch aneh yang menghasilkan gradien raksasa — tanpa pembatas, satu langkah bisa merusak seluruh model.
- **Kenapa dipilih:** murah, aman, mencegah ledakan langkah — terutama penting saat memakai AMP. Lihat [src/engine.py:53-55](src/engine.py#L53-L55) dan [config.py:50](config.py#L50).

### 6.3 `seed = 42`
- **Fungsi:** mengunci semua keacakan (urutan data, augmentasi, inisialisasi).
- **Analogi:** mengocok kartu dengan **pola yang sama persis** tiap kali — sehingga eksperimen bisa **diulang dan dibandingkan secara adil**.
- **Kenapa dipilih:** wajib untuk laporan ilmiah — hasil harus **reproducible**. (Angka 42 cuma konvensi.) Lihat [config.py:52](config.py#L52).

---

## 7. Parameter AUGMENTASI DATA — "menggandakan data secara gratis"

Hanya aktif saat **training** (validasi tidak diaugmentasi, agar pengukuran jujur). Lihat [src/transforms.py:67-71](src/transforms.py#L67-L71).

### 7.1 `RandomHorizontalFlip(0.5)` — balik kiri-kanan, 50% peluang
- **Kenapa dipilih:** posisi sel embrio **tidak punya orientasi baku** (sel di kiri/kanan sama saja). Membalik gambar = contoh "baru" yang valid → model belajar bentuk, bukan posisi. Probabilitas `0.5` = setengah batch dibalik, setengah tidak (variasi seimbang).

### 7.2 `RandomPhotometricDistort(0.3)` — ubah kecerahan/kontras ±20%, 30% peluang
- **Kenapa dipilih:** foto mikroskop sering beda **pencahayaan** antar sesi. Variasi terang-gelap ringan membuat model **tahan** terhadap perbedaan ini.
- **Kenapa cuma `±20%` dan `0.3` (tidak lebih agresif):** augmentasi medis harus **hati-hati** — distorsi terlalu kuat bisa **menghancurkan ciri penting** (mis. batas `fragment` jadi hilang). Jadi sengaja dibuat ringan.

> **Inti augmentasi:** dataset cuma 1232 gambar. Augmentasi membuat model **seolah** melihat lebih banyak variasi → **mengurangi overfit tanpa biaya pengumpulan data baru.**

---

## 8. Kepala MASK — `hidden_layer = 256`
- **Fungsi:** lebar lapisan tersembunyi di kepala mask (yang menggambar kontur per piksel).
- **Kenapa dipilih `256`:** ini **nilai default resmi** `MaskRCNNPredictor` torchvision. Tidak diubah karena sudah terbukti baik dan mengubahnya tanpa alasan kuat hanya menambah risiko. Lihat [src/model.py:50-52](src/model.py#L50-L52).

---

## 9. Ringkasan untuk laporan (1 paragraf)

> Pemilihan hyperparameter pada proyek ini didorong oleh tiga batasan: **dataset kecil (1232 gambar)**, **GPU terbatas (RTX 3050 4GB)**, dan **tugas deteksi+segmentasi sel embrio**. Karena data sedikit, dipakai **transfer learning** (`pretrained=COCO`) dengan hanya **3 lapis backbone** yang dilatih ulang dan **augmentasi ringan** untuk menahan overfit. Karena VRAM kecil, dipakai **batch 2 + gradient accumulation 2** (batch efektif 4), **resolusi 512**, dan **mixed precision (AMP)** agar muat di memori. Untuk kestabilan dipakai **SGD lr=0.005, momentum 0.9, weight_decay 5e-4** (rujukan resmi Mask R-CNN), dengan **warmup 500 langkah** dan **step-decay (×0.1 tiap 8 epoch)** agar belajar cepat di awal lalu halus di akhir, serta **gradient clipping 5.0** sebagai pengaman. Hasilnya: akurasi mencapai **mAP@.5 = 0.811** dan **plateau di epoch 14**, membuktikan **20 epoch sudah memadai**.

---

## 10. Rekomendasi tuning lanjutan (kalau mau eksperimen)

| Yang diubah | Coba nilai | Kapan/Kenapa |
|---|---|---|
| `min_size` | `512 → 800` | Jika pindah ke Colab T4/A100; biasanya `fragment` AP naik |
| `trainable_backbone_layers` | `3 → 4` | Jika model kurang nangkap ciri embrio (dan VRAM cukup) |
| `epochs` | `20 → 14` | Hemat waktu; toh plateau di 14 (pakai `best.pth`) |
| `lr` | `0.005 → 0.0025` | Jika loss sempat tidak stabil di awal |
| `RandomPhotometricDistort` | `0.3 → 0.5` | Jika data uji punya variasi pencahayaan besar |
| augmentasi rotasi | tambahkan | Sel bisa di orientasi apa saja → bisa bantu generalisasi |

> **Cara membandingkan dengan adil:** ubah **satu parameter saja** per eksperimen, jaga `seed=42` tetap, lalu bandingkan **mAP@.5 terbaik**. Itulah metode tuning yang benar.

---

### Lampiran — kaitan ke dokumen lain
- **Cara/flow tuning bekerja** (loop koreksi, analogi keran): [CARA_TUNING.md](CARA_TUNING.md)
- **Pemahaman kode keseluruhan**: [PEMAHAMAN_KODE.md](PEMAHAMAN_KODE.md)
- **Nilai parameter (sumber kebenaran)**: [config.py](config.py)
