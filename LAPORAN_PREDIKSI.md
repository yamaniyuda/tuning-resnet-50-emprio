# Laporan Prediksi Model — Emprio (Mask R-CNN ResNet-50)

> Evaluasi model **`checkpoints/best_maskrcnn.pth`** pada **316 gambar set validasi**
> (yang **tidak pernah dilihat** model saat training). Semua grafik & angka di sini
> dihasilkan dari **inferensi nyata**, bukan asumsi.
>
> Skrip pembuat laporan: [doc/predict_report.py](doc/predict_report.py) ·
> Angka mentah: [doc/img/pred/summary.json](doc/img/pred/summary.json)
>
> **Cara memperbarui** (jika model dilatih ulang): `python doc/predict_report.py`

---

## 1. Ringkasan eksekutif (untuk laporan)

| Metrik | Nilai | Arti sederhana |
|---|---|---|
| **mAP@.5** | **0.814** | Rata-rata akurasi deteksi (kotak harus tumpang ≥50% dgn objek asli) |
| **mAP@.75** | **0.610** | Akurasi dengan syarat kotak **lebih ketat** (tumpang ≥75%) |
| **mAP@[.5:.95]** | **0.569** | Metrik gaya COCO (rata-rata berbagai tingkat keketatan) |
| Rata-rata IoU deteksi cocok | **0.871** | Saat model benar, kotaknya **sangat pas** menempel objek |
| Objek dievaluasi | 1733 `cell` + 998 `fragment` | dari 316 gambar |

> **Kesimpulan 1 kalimat:** model **sangat kuat untuk `cell`** (presisi 97%, kotak pas), tetapi **`fragment` masih jadi titik lemah** — banyak deteksi palsu dan letak kotak kurang presisi.

---

## 2. Metodologi (cara grafik ini dibuat)

```
best_maskrcnn.pth  ──►  jalankan di 316 gambar validasi  ──►  kumpulkan:
                                                              • kotak + skor prediksi
                                                              • kotak + label asli (GT)
                                                              │
                          cocokkan prediksi↔asli (IoU ≥ 0.5) ─┘
                                                              │
                                          ┌───────────────────┼───────────────────┐
                                       grafik              metrik (AP)        confusion
```

- **Ambang operasi (skor ≥ 0.5):** dipakai untuk confusion matrix, heatmap, hitung jumlah, IoU.
- **Ambang kumpul (skor ≥ 0.05):** dipakai untuk kurva PR & histogram skor (perlu semua kandidat).
- **Cocok (match):** sebuah prediksi dihitung benar jika IoU dengan objek asli **≥ 0.5** dan kelasnya sama.

---

## 3. Akurasi per kelas (Average Precision)

![AP per kelas](doc/img/pred/04_ap_per_kelas.png)

| Kelas | AP@.5 | AP@.75 | AP@[.5:.95] |
|---|---|---|---|
| **cell** | **0.898** | **0.835** | 0.723 |
| **fragment** | 0.730 | **0.385** | 0.416 |

**Bacaan untuk laporan:**
- **`cell` hampir sempurna.** Dari .5 ke .75 nyaris tidak turun (0.898 → 0.835) → artinya kotak `cell` **memang pas**, bukan cuma "kira-kira kena".
- **`fragment` anjlok tajam** dari .5 ke .75 (0.730 → **0.385**). Ini sinyal khas: model **menemukan** fragment, tapi **letak/ukuran kotaknya kurang presisi**. Wajar — fragment kecil, bentuknya tidak beraturan, dan batasnya samar.

---

## 4. Confusion Matrix — jenis kesalahan model

![Confusion matrix](doc/img/pred/02_confusion_matrix.png)

|  | pred cell | pred fragment | pred background (terlewat) |
|---|---|---|---|
| **GT cell** | **1513** ✅ | 4 | 216 |
| **GT fragment** | 0 | **744** ✅ | 254 |
| **GT background (palsu)** | 39 | 511 | — |

Dari sini bisa dihitung metrik klasik:

| Kelas | Precision (tebakan benar) | Recall (objek tertangkap) |
|---|---|---|
| **cell** | 1513/1552 = **97.5%** | 1513/1733 = **87.3%** |
| **fragment** | 744/1259 = **59.1%** | 744/998 = **74.5%** |

**Tiga temuan penting:**
1. **Hampir tidak ada salah kelas.** `cell` ditebak `fragment` cuma **4×**, `fragment` ditebak `cell` **0×**. Artinya kedua kelas **mudah dibedakan** model — masalahnya bukan "salah jenis", melainkan "terlewat" atau "deteksi palsu".
2. **`fragment` banyak deteksi palsu (511).** Inilah penyebab precision fragment cuma 59% — model sering "melihat" fragment yang sebenarnya tidak ada (latar / tekstur dianggap fragment).
3. **Ada objek terlewat:** 216 `cell` dan 254 `fragment` tidak terdeteksi pada ambang 0.5.

---

## 5. Heatmap spasial — DI MANA objek terdeteksi

![Heatmap spasial](doc/img/pred/01_heatmap_spasial.png)

Setiap deteksi/objek diletakkan titik pusatnya pada peta bidang gambar 800×800, lalu dihaluskan. **Makin terang = makin sering ada objek di posisi itu.**

**Bacaan untuk laporan:**
- Pola **Prediksi (baris atas)** sangat mirip pola **Ground-Truth (baris bawah)** → secara spasial model **menebak di tempat yang benar**, tidak ngawur ke pinggir.
- Objek (terutama `cell`) **terpusat di tengah frame** — konsisten dengan citra mikroskop embrio yang selalu diletakkan di tengah. Ini bukti model belajar konteks yang benar, bukan menghafal posisi acak.

---

## 6. Kurva Precision–Recall

![Precision-Recall](doc/img/pred/03_precision_recall.png)

- Kurva **`cell`** menempel tinggi di kanan-atas → presisi tetap tinggi meski recall dinaikkan = model andal.
- Kurva **`fragment`** turun lebih cepat → menaikkan recall (menangkap lebih banyak fragment) **menurunkan presisi** (makin banyak salah). Ini menggambarkan trade-off yang harus dipilih lewat **ambang skor**.

> **Manfaat praktis:** kurva ini membantu memilih ambang skor optimal untuk fragment, bukan asal pakai 0.5.

---

## 7. Distribusi skor keyakinan (benar vs salah)

![Distribusi skor](doc/img/pred/05_distribusi_skor.png)

- Deteksi **benar (TP)** menumpuk di **skor tinggi** → saat model yakin, biasanya memang benar.
- Deteksi **salah (FP)** banyak di **skor rendah** → bisa dipangkas dengan **menaikkan ambang skor**.
- Garis putus-putus = ambang 0.5 saat ini. Menggesernya ke kanan akan **mengurangi deteksi palsu** (terutama fragment) dengan ongkos kehilangan sedikit deteksi benar.

---

## 8. Kualitas letak kotak (distribusi IoU)

![Distribusi IoU](doc/img/pred/06_distribusi_iou.png)

- Rata-rata IoU deteksi yang cocok = **0.871**, dengan puncak menumpuk dekat **0.9–1.0**.
- Artinya: **saat model mendeteksi objek, kotaknya sangat pas** menempel ke bentuk asli. Kelemahan model bukan pada "presisi kotak saat benar", melainkan pada **jumlah objek yang terlewat / palsu**.

---

## 9. Ketepatan jumlah objek per gambar

![Jumlah prediksi vs asli](doc/img/pred/07_jumlah_prediksi_vs_asli.png)

- Untuk **`cell`**, titik-titik rapat di garis ideal → **jumlah cell per gambar diprediksi akurat**.
- Untuk **`fragment`**, sebaran lebih lebar dan condong **di atas garis** (sering kelebihan hitung) → konsisten dengan 511 deteksi palsu fragment.

![Total objek](doc/img/pred/09_total_objek.png)

| Kelas | Total asli (GT) | Total prediksi (skor≥0.5) | Selisih |
|---|---|---|---|
| cell | 1733 | 1552 | −181 (sedikit kurang) |
| fragment | 998 | 1259 | +261 (kelebihan) |

---

## 10. Sebaran jumlah deteksi per gambar

![Deteksi per gambar](doc/img/pred/08_deteksi_per_gambar.png)

Rata-rata **8.9 deteksi/gambar** (skor≥0.5). Sebaran wajar, tidak ada gambar yang "meledak" jadi ratusan deteksi (tanda model stabil, tidak menyemprot kotak sembarangan).

---

## 11. Kesimpulan & rekomendasi

### Kesimpulan
- **Model layak pakai untuk `cell`**: precision **97.5%**, recall **87.3%**, kotak sangat pas (IoU 0.87). Untuk tugas menghitung & melingkari sel embrio, hasil ini kuat.
- **`fragment` adalah pekerjaan rumah utama**: precision hanya **59%** (banyak alarm palsu) dan AP@.75 turun ke **0.385** (kotak kurang presisi).
- **Tidak ada kebingungan antar-kelas** — error berupa *terlewat* dan *palsu*, bukan *salah jenis*.

### Rekomendasi perbaikan (terukur dari grafik di atas)
| Masalah | Bukti grafik | Aksi yang disarankan |
|---|---|---|
| Banyak fragment palsu | confusion (511 FP), distribusi skor | Naikkan **ambang skor fragment** ke ~0.6–0.7 (lihat kurva PR §6) |
| Kotak fragment kurang presisi | AP@.75 fragment 0.385 (§3) | Latih ulang di **resolusi 800** (saat ini 512) di Colab T4 → detail kecil lebih tajam |
| Fragment terlewat (254) | confusion baris fragment | Tambah/augmentasi data fragment; fragment kecil butuh lebih banyak contoh |
| cell sedikit terlewat (216) | confusion baris cell | Turunkan ambang cell sedikit, atau cek anotasi sel yang menempel/tumpang |

> **Catatan reproduksibilitas:** seluruh laporan dapat dibuat ulang dengan satu perintah
> `python doc/predict_report.py` — sehingga setiap kali model dilatih ulang, grafik & angka
> di dokumen ini otomatis mengikuti hasil terbaru.

---

### Lampiran — daftar grafik
| File | Isi |
|---|---|
| [01_heatmap_spasial.png](doc/img/pred/01_heatmap_spasial.png) | Heatmap lokasi deteksi vs asli |
| [02_confusion_matrix.png](doc/img/pred/02_confusion_matrix.png) | Jenis kesalahan (benar/terlewat/palsu) |
| [03_precision_recall.png](doc/img/pred/03_precision_recall.png) | Kurva PR per kelas |
| [04_ap_per_kelas.png](doc/img/pred/04_ap_per_kelas.png) | AP@.5 / .75 / [.5:.95] |
| [05_distribusi_skor.png](doc/img/pred/05_distribusi_skor.png) | Skor TP vs FP |
| [06_distribusi_iou.png](doc/img/pred/06_distribusi_iou.png) | Kualitas letak kotak |
| [07_jumlah_prediksi_vs_asli.png](doc/img/pred/07_jumlah_prediksi_vs_asli.png) | Ketepatan jumlah per gambar |
| [08_deteksi_per_gambar.png](doc/img/pred/08_deteksi_per_gambar.png) | Sebaran jumlah deteksi |
| [09_total_objek.png](doc/img/pred/09_total_objek.png) | Total objek prediksi vs asli |
