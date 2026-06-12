# Laporan Tuning untuk Presentasi — Deteksi Embrio (Mask R-CNN ResNet-50)

> **Tujuan dokumen:** bahan presentasi yang menjawab dua pertanyaan inti penguji:
> 1. **Kenapa METODE tuning ini yang dipilih?** (transfer learning, Mask R-CNN)
> 2. **Kenapa setiap PARAMETER di-set seperti itu?**
>
> Disusun **ber-alur slide** (Slide 0 → 15). Tiap slide punya **poin bicara** singkat.
> Detail teknis tiap parameter → lihat [ALASAN_TUNING.md](ALASAN_TUNING.md).
> Sumber angka: `train.log`, [LAPORAN_PREDIKSI.md](LAPORAN_PREDIKSI.md), [config.py](config.py).

---

## SLIDE 0 — Judul

**Fine-Tuning ResNet-50 (Mask R-CNN) untuk Deteksi & Segmentasi Sel Embrio**

Dataset: CleavageEmbryov1.1 (format COCO) · 2 kelas: `cell`, `fragment`

> 🎤 *Poin bicara:* "Saya tidak melatih model dari nol. Saya mengambil model yang sudah pintar (pretrained COCO), lalu **menyesuaikannya** untuk mengenali sel embrio. Proses penyesuaian inilah yang disebut **tuning / fine-tuning**."

---

## SLIDE 1 — Masalah & Tujuan

| Aspek | Detail |
|---|---|
| **Masalah** | Menghitung jumlah sel & fragment dalam citra mikroskop embrio, plus menggambar **bentuk** (kontur) tiap objek |
| **Input** | 1 gambar embrio (mikroskop), ~800×800 px |
| **Output** | Jumlah `cell` + `fragment`, kontur tiap objek, skor keyakinan, indikasi grade kualitas |
| **Kenapa penting** | Mendukung keputusan klinis (kualitas embrio) secara objektif & cepat |

> 🎤 *Poin bicara:* "Output-nya bukan sekadar gambar berkotak, tapi **angka yang bisa dipakai mengambil keputusan**: berapa sel, berapa fragment, dan tingkat fragmentasinya."

---

## SLIDE 2 — Kenapa TIDAK Latih dari Nol? (Inti pemilihan metode)

```
                  Dataset saya: 1.232 gambar latih
                              │
        ┌─────────────────────┴─────────────────────┐
   Latih dari NOL                            TRANSFER LEARNING  ✅ (dipilih)
   (bobot acak)                              (mulai dari bobot COCO)
        │                                            │
  Butuh JUTAAN gambar                        Cukup ribuan gambar
  Training berhari-hari                      Training beberapa jam
  Akurasi akhir rendah                       Akurasi tinggi & cepat naik
```

**Analogi:** daripada mengajari **bayi** mengenali bentuk dari nol, saya ambil **orang dewasa yang sudah bisa melihat** (sudah paham tepi, lingkaran, tekstur dari 118.000 gambar COCO), lalu cukup **ajari istilah baru**: "yang bulat ini namanya *cell*, serpihan ini *fragment*".

> 🎤 *Poin bicara — bukti angka:* "Di **epoch 1 saja** mAP sudah **0.612** (cell 0.901). Mustahil secepat itu kalau mulai dari acak — itu bukti 'otak COCO' membawa pemahaman bentuk."

---

## SLIDE 3 — Kenapa Mask R-CNN? (Pemilihan arsitektur)

| Pilihan | Output | Cocok? |
|---|---|---|
| YOLO | Kotak, sangat cepat | ❌ tidak ada kontur/mask; presisi bentuk kurang |
| Faster R-CNN | **Kotak** saja | ⚠️ bisa, tapi cuma kotak (sel itu **bulat**, kotak kurang pas) |
| **Mask R-CNN** ✅ | Kotak **+ mask piksel (kontur)** | ✅ menggambar **bentuk sel** mengikuti lekukannya |

**Alasan:** sel embrio berbentuk **bulat & saling menempel**. Kotak saja kurang menggambarkan bentuk; **mask** memberi kontur per piksel → ukuran/luas objek lebih akurat → tingkat fragmentasi lebih tepat.

**Harga yang dibayar:** Mask R-CNN lebih berat di VRAM. Karena GPU hanya **RTX 3050 4GB**, ini memaksa banyak keputusan hemat-memori di slide-slide berikut.

> 🎤 *Poin bicara:* "Mask R-CNN dipilih karena butuh **bentuk**, bukan cuma kotak. Konsekuensinya berat di memori — dan itu yang membentuk semua parameter saya."

---

## SLIDE 4 — Arsitektur & Bagian yang Diganti

```
        Gambar embrio
             │
        ┌────▼─────┐   Backbone ResNet-50  (ekstraksi fitur: tepi→tekstur→bentuk)
        │ ResNet-50│   stage 1-2 DIBEKUKAN · stage 3-5 DILATIH
        └────┬─────┘
        ┌────▼─────┐   FPN (gabung fitur multi-skala: objek besar & kecil)
        │   FPN    │
        └────┬─────┘
        ┌────▼─────┐   RPN (usulkan "di sini mungkin ada objek")
        │   RPN    │
        └────┬─────┘
        ┌────▼──────────────┐
        │   ROI Heads        │
        │  ┌──────────────┐  │  ← Box head  : DIGANTI (91 kelas COCO → 3 kelas)
        │  │ box predictor│  │
        │  ├──────────────┤  │  ← Mask head : DIGANTI (91 → 3 kelas)
        │  │ mask predictor│ │
        │  └──────────────┘  │
        └────────────────────┘
             │
   Output: kotak + mask + label + skor
```

**Yang diganti** ([src/model.py:45-52](src/model.py#L45-L52)): hanya **2 kepala terakhir** (box & mask predictor) — dari 91 kelas COCO menjadi **3 kelas** (`__background__`, `cell`, `fragment`). Sisanya warisan pretrained.

> 🎤 *Poin bicara:* "Saya hanya mengganti **kepala** model agar keluarannya 3 kelas, bukan 91. Tubuh model (yang sudah pintar melihat) tetap dipakai."

---

## SLIDE 5 — Peta Keputusan: 3 Batasan → Semua Parameter

Pesan utama untuk penguji: **parameter ini bukan diacak — semuanya turunan dari 3 batasan nyata.**

```
  BATASAN                         →  PARAMETER yang dipengaruhi
  ─────────────────────────────────────────────────────────────
  Dataset KECIL (1.232 gbr)       →  pretrained=True, augmentasi,
                                      trainable_layers=3 (anti-overfit),
                                      epochs cukup (20)
  GPU TERBATAS (3050 4GB)         →  batch=2 + grad_accum=2, resolusi=512,
                                      AMP=True, backbone sebagian dibekukan
  TUGAS: bentuk sel bulat         →  Mask R-CNN, resolusi tak boleh kekecilan
```

> 🎤 *Poin bicara:* "Setiap kali ditanya 'kenapa nilai ini?', jawabannya menunjuk ke salah satu dari 3 batasan ini: data sedikit, VRAM kecil, atau butuh bentuk."

---

## SLIDE 6 — Parameter MODEL

| Parameter | Nilai | Kenapa (1 kalimat) |
|---|---|---|
| `pretrained` | `True` (COCO_V1) | Data sedikit → **pinjam otak** yang sudah pintar |
| `trainable_backbone_layers` | `3` (dari 0–5) | Kompromi: cukup beradaptasi, tapi hemat VRAM & **anti-overfit** |
| `min_size` / `max_size` | `512` / `800` | Sel kecil butuh detail; **512 muat di 4GB** (asli 800 OOM) |

**Analogi `trainable_layers=3`:** karyawan berpengalaman pindah divisi — **pengetahuan dasar (lihat tepi/warna) tidak diajari ulang (dibekukan)**, cukup asah 3 lapis teratas agar nyambung dengan "sel embrio".

> 🎤 *Poin bicara:* "Melatih semua lapisan (5) boros memori **dan** mudah hafalan di data kecil. Membekukan semua (0) bikin model tak beradaptasi. **3 = titik tengah**."

---

## SLIDE 7 — Parameter TRAINING

| Parameter | Nilai | Kenapa |
|---|---|---|
| `batch_size` | `2` | Maksimum yang **muat di 4GB** |
| `grad_accum_steps` | `2` | Batch **efektif = 2×2 = 4** tanpa nambah VRAM |
| `epochs` | `20` | Akurasi **plateau** di epoch 14 → 20 cukup + sedikit cadangan |
| `num_workers` | `4` | 4 "asisten" menyiapkan data agar GPU tak menunggu |

**Analogi grad accumulation:** mau angkat 4 galon tapi tangan kuat 2 → **angkat 2, taruh, angkat 2 lagi, baru hitung total**. Hasil = seperti angkat 4 sekaligus, tanpa perlu tangan lebih kuat.

> 🎤 *Poin bicara:* "Batch 2 itu 'berisik' (arah koreksi goyang). Gradient accumulation menambal itu — batch efektif jadi 4, **gratis** dari sisi memori."

---

## SLIDE 8 — Parameter OPTIMIZER (SGD)

> Optimizer: **SGD + momentum** — pilihan resmi torchvision untuk Mask R-CNN. Lebih hemat memori dari Adam (Adam simpan state ekstra per bobot → boros di 4GB).

| Parameter | Nilai | Analogi & alasan |
|---|---|---|
| `lr` (learning rate) | `0.005` | **Seberapa besar memutar keran** tiap langkah. Nilai rujukan resmi untuk batch kecil. Kebesaran → loss `NaN`; kekecilan → lambat |
| `momentum` | `0.9` | Bola menggelinding mulus melewati lubang kecil → koreksi tak zigzag |
| `weight_decay` | `5e-4` | **Rem ringan** (pita karet ke nol) → cegah hafalan; penting karena data kecil |

> 🎤 *Poin bicara:* "lr = `0.005` bukan tebakan. Paper Mask R-CNN pakai `0.02` untuk batch 16; batch saya 4× lebih kecil → di-skala turun jadi ~`0.005`."

---

## SLIDE 9 — Jadwal LEARNING RATE (kunci "belajar halus")

```
 lr
0.005 ┤████████ (epoch 1-8: eksplorasi cepat)
      │        ╲
0.0005┤         ████████ (epoch 9-16: presisi, ×0.1)
      │                 ╲
5e-5  ┤                  ████ (epoch 17-20: finishing halus)
      └──────────────────────► epoch
       ▲ warmup 500 langkah pertama: lr naik PELAN dari ~0 dulu
```

| Parameter | Nilai | Kenapa |
|---|---|---|
| `warmup_iters` | `500` | Kepala model **baru diganti (masih acak)** → kalau langsung dihantam lr penuh, loss meledak `NaN`. Dipanaskan dulu |
| `lr_step_size` / `lr_gamma` | `8` / `0.1` | Tiap 8 epoch lr ×0.1 → cepat di awal, **halus di akhir** |

**Analogi:** menyetel keran air panas — **awal putar besar** (cepat dekat suhu pas), **mendekati pas putar makin halus** biar tak kelewatan.

> 🎤 *Poin bicara — bukti:* "Di log, lr mulai dari `1.5e-05` lalu naik bertahap — itu warmup bekerja. Tanpa warmup, kepala acak sering bikin loss `NaN` di awal."

---

## SLIDE 10 — Parameter STABILITAS & EFISIENSI (biar muat 4GB & tak meledak)

| Parameter | Nilai | Fungsi | Analogi |
|---|---|---|---|
| `amp` (mixed precision) | `True` | Sebagian hitung 16-bit, bukan 32-bit | Catat **2 desimal, bukan 8** → separuh memori, sama akurat. **Kunci agar muat 4GB** |
| `clip_grad_norm` | `5.0` | Potong gradien raksasa | **Sabuk pengaman** — 1 batch aneh tak merusak seluruh model |
| Skip batch `NaN/Inf` | aktif | Lewati batch bermasalah | Jaga-jaga efek samping AMP, training tak crash |
| `seed` | `42` | Kunci keacakan | Kocok kartu pola sama → **bisa diulang** (reproducible) |

> 🎤 *Poin bicara:* "AMP itu bukan opsional di sini — **tanpa AMP, Mask R-CNN hampir pasti OOM di 4GB**."

---

## SLIDE 11 — AUGMENTASI DATA (gandakan data gratis)

Hanya aktif saat **training** (validasi tidak diaugmentasi → pengukuran jujur).

| Augmentasi | Nilai | Kenapa & kenapa RINGAN |
|---|---|---|
| `RandomHorizontalFlip` | `0.5` | Sel tak punya orientasi baku → balik kiri-kanan = contoh "baru" valid |
| `RandomPhotometricDistort` | `0.3` (±20%) | Mikroskop beda pencahayaan antar sesi → model jadi tahan. **Sengaja ringan**: distorsi kuat bisa hancurkan batas `fragment` |

> 🎤 *Poin bicara:* "Data medis tak boleh diaugmentasi agresif — bisa menghapus ciri penting. Maka saya pilih augmentasi **ringan & aman**."

---

## SLIDE 12 — HASIL: Kurva Belajar & Bukti "20 Epoch Cukup"

Angka asli dari `train.log` (mAP@.5 di set validasi):

```
mAP@.5
0.81 ┤                  ╭──●────────────────  ← plateau (epoch 14: 0.811 TERBAIK)
0.78 ┤            ╭──●──╯
0.74 ┤      ╭──●──╯
0.71 ┤   ╭──╯
0.61 ┤●──╯  ← epoch 1 sudah 0.612 (bukti transfer learning)
     └──┬───┬───┬───┬───┬───┬───┬───┬───┬───┬──► epoch
        1   3   5   7   9  11  13 [14] 16  18  20
```

| Epoch | loss | mAP@.5 | fragment AP |
|---|---|---|---|
| 1 | 1.00 | 0.612 | 0.324 |
| 5 | 0.43 | 0.785 | 0.665 |
| 9 | 0.33 | 0.809 | 0.720 |
| **14 ⭐** | 0.30 | **0.811 (terbaik)** | 0.725 |
| 20 | 0.29 | 0.808 | 0.718 |

> 🎤 *Poin bicara:* "Dari epoch 14 ke 20, mAP **tidak naik lagi** (malah turun tipis). Ini **bukti empiris** bahwa 20 epoch sudah memadai — lebih dari itu hanya buang waktu & listrik."

---

## SLIDE 13 — HASIL: Kualitas per Kelas (jujur soal kelemahan)

Evaluasi model `best_maskrcnn.pth` pada **316 gambar validasi** (lihat [LAPORAN_PREDIKSI.md](LAPORAN_PREDIKSI.md)):

| Metrik | Nilai | Arti |
|---|---|---|
| **mAP@.5** | **0.814** | Akurasi deteksi rata-rata (tumpang ≥50%) |
| **mAP@.75** | 0.610 | Dengan syarat kotak lebih ketat |
| **mAP@[.5:.95]** | 0.569 | Metrik gaya COCO |
| Rata-rata IoU saat cocok | 0.871 | Saat benar, kotaknya **sangat pas** |

- ✅ **`cell` sangat kuat** (presisi ~97%, kotak pas)
- ⚠️ **`fragment` titik lemah** (lebih kecil, mirip-mirip → lebih banyak salah deteksi)

> 🎤 *Poin bicara:* "Saya tidak menyembunyikan kelemahan: `fragment` lebih sulit karena objeknya kecil & ambigu. Ini arah perbaikan ke depan (resolusi lebih tinggi via Colab)."

---

## SLIDE 14 — DEMO: 1 Gambar Nyata (`image.png`)

```
python predict_dashboard.py --image image.png
```

Hasil model pada gambar uji:

| Sel (cell) | Fragment | Fragmentasi | Grade | Keyakinan rata² |
|---|---|---|---|---|
| **6** | **1** | 1.4% | **Grade 1 (Ringan)** | **91%** |

Output dashboard tersimpan di [outputs/dashboard/dash_image.png](outputs/dashboard/dash_image.png) — berisi gambar berkontur + grafik jumlah objek + grafik keyakinan + kartu keputusan.

> 🎤 *Poin bicara:* "Ini bukan teori — model berjalan nyata pada gambar ini, menghasilkan **6 sel, 1 fragment, fragmentasi 1.4% → Grade 1**, dengan keyakinan 91%."

---

## SLIDE 15 — Kesimpulan & Pengembangan

**Kesimpulan (1 paragraf):**
> Pemilihan metode & parameter didorong **3 batasan**: data kecil (1.232 gambar), GPU 4GB, dan tugas segmentasi sel bulat. Karena itu dipakai **transfer learning** (pretrained COCO) + **Mask R-CNN**, dengan **batch efektif 4, resolusi 512, AMP, dan augmentasi ringan** agar muat di memori sekaligus menahan overfit. Hasilnya **mAP@.5 = 0.814** dan **plateau di epoch 14** — membuktikan konfigurasi sudah tepat & efisien.

**Pengembangan lanjutan:**
| Ide | Kenapa |
|---|---|
| `min_size` 512 → 800 (Colab T4/A100) | Biasanya menaikkan AP `fragment` |
| `trainable_layers` 3 → 4 | Jika butuh nangkap ciri embrio lebih dalam (VRAM cukup) |
| Tambah augmentasi rotasi | Sel bisa di orientasi apa saja |
| Tambah data `fragment` | Atasi kelemahan kelas lemah |

---

## Lampiran — Navigasi Dokumen

| Butuh… | Buka |
|---|---|
| **Detail tiap parameter** (fungsi, analogi, efek kalau salah) | [ALASAN_TUNING.md](ALASAN_TUNING.md) |
| **Cara kerja loop tuning** (analogi keran, koreksi) | [CARA_TUNING.md](CARA_TUNING.md) |
| **Laporan evaluasi prediksi** (grafik, confusion) | [LAPORAN_PREDIKSI.md](LAPORAN_PREDIKSI.md) |
| **Pemahaman kode keseluruhan** | [PEMAHAMAN_KODE.md](PEMAHAMAN_KODE.md) |
| **Nilai parameter (sumber kebenaran)** | [config.py](config.py) |
| **Cara menjalankan & training** | [README.md](README.md) |

> **Aturan tuning yang benar (untuk ditanya penguji):** ubah **satu parameter per eksperimen**, jaga `seed=42` tetap, bandingkan **mAP@.5 terbaik**. Itulah metode tuning yang ilmiah & adil.
