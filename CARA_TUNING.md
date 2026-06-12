# Cara & Flow Tuning — versi paling sederhana

> Fokus satu pertanyaan: **"Bagaimana model awal itu di-tuning? Cara & flow-nya gimana?"**
> Dijelaskan pakai analogi keran air + angka ASLI dari training Anda.

---

## Inti dalam 1 kalimat

> **Tuning = mengulang ribuan kali siklus kecil: model menebak → diukur seberapa meleset → tiap bobot digeser sedikit ke arah yang benar.** Lama-lama tebakannya makin tepat.

Tidak ada "bongkar mesin". Yang terjadi cuma **angka-angka di dalam model (bobot) bergeser pelan-pelan**, didorong oleh kesalahannya sendiri.

---

## Analogi keran air (ini kunci paham gradient descent)

Bayangkan menyetel keran biar air **pas hangat**:

| Di keran air | Di training model |
|---|---|
| Kamu mau air suhu 38°C | **Kunci jawaban** (label kotak asli) |
| Kamu rasakan air keluar 50°C | **Tebakan model** (forward) |
| "Kepanasan 12°C!" | **Loss** (seberapa meleset) |
| "Berarti putar keran ke arah dingin" | **Gradien** (arah perbaikan tiap bobot) |
| Putar keran **sedikit** | **optimizer.step()** (geser bobot; seberapa banyak diputar = *learning rate*) |
| Rasakan lagi, putar lagi... | **Ulangi** ribuan kali |
| Akhirnya pas 38°C | **Model terlatih** (loss kecil) |

Kamu tidak pernah langsung tahu putaran yang benar — kamu **mendekat sedikit demi sedikit** lewat coba-rasakan-koreksi. Persis itu yang model lakukan dengan jutaan "keran" (bobot) sekaligus.

---

## Flow lengkapnya (diagram)

![Loop tuning](doc/img/T1_loop.png)

Perhatikan: ada **dua lingkaran**:
- Lingkaran kecil (langkah 1→5): satu **batch** → diulang ~308× per epoch.
- Lingkaran besar (lewat evaluasi): satu **epoch** → diulang 20×.

---

## Apa yang BENAR-BENAR berubah saat "geser bobot"?

Model punya ±41 juta angka (bobot). "Belajar" = tiap angka digeser dikit. Contoh **satu** bobot:

![Satu bobot bergeser](doc/img/T2_satu_bobot.png)

Rumusnya (disederhanakan): `bobot_baru = bobot_lama − (learning_rate × gradien)`.
Geseran tiap langkah **sangat kecil**, tapi dilakukan **jutaan bobot × ribuan langkah** → efeknya besar.

---

## BUKTI tuning terjadi — angka asli dari `train.log` Anda

Ini bukan teori. Selama 20 epoch, lihat loss (kesalahan) **turun** dan mAP (akurasi) **naik**:

| Epoch | loss (makin kecil = makin benar) | mAP@.5 (akurasi) | fragment |
|---|---|---|---|
| 1 | 4.64 → **1.00** | 0.612 | 0.324 |
| 5 | ~0.40 | ~0.79 | ~0.65 |
| 14 ⭐ | 0.30 | **0.811** (terbaik) | 0.725 |
| 20 | **0.29** | 0.808 | 0.718 |

- **Epoch 1:** model baru (kepala masih acak) → banyak meleset → loss 4.64.
- **Tiap batch:** keran diputar sedikit (langkah 1→5 di diagram).
- **Setelah ~5.800 putaran** (308 batch × ~19 epoch): air sudah pas → loss 0.29, akurasi 81%.

Itulah "tuning": **bukan satu kejadian, tapi 5.800 koreksi kecil** yang menumpuk.

---

## Di mana tiap langkah ada di kode?

| Langkah di diagram | Kode |
|---|---|
| Model awal: otak COCO + ganti kepala | [src/model.py:32-44](src/model.py#L32-L44) |
| 1. Ambil gambar + kunci jawaban | [src/dataset.py:63-89](src/dataset.py#L63-L89) |
| 2. Menebak + 3. Loss | [src/engine.py:40-42](src/engine.py#L40-L42) — `model(images, targets)` |
| 4. Gradien (backward) | [src/engine.py:50](src/engine.py#L50) — `.backward()` |
| 5. Geser bobot | [src/engine.py:56](src/engine.py#L56) — `optimizer.step()` |
| 6. Evaluasi mAP | [src/engine.py:141](src/engine.py#L141) — `evaluate()` |
| Pengatur seluruh loop | [train.py:118-164](train.py#L118-L164) |

> **Ringkas:** model awal (otak COCO, kepala baru yang masih bodoh) → masuk loop koreksi (tebak–ukur meleset–geser bobot) → diulang ribuan kali sampai tebakannya tepat. Hasilnya disimpan jadi `best.pth`.
