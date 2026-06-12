# -*- coding: utf-8 -*-
"""Rakit Pemahaman_Kode.docx: teks + tabel + diagram PNG (hasil mermaid-cli)."""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image as PILImage

HERE = Path(__file__).resolve().parent
IMG = HERE / "img"
OUT = HERE / "Pemahaman_Kode.docx"

MAX_W = 6.8   # inci  (lebar area teks A4 margin 0.7")
MAX_H = 9.3   # inci  (tinggi area teks A4)
CENTER = WD_ALIGN_PARAGRAPH.CENTER

doc = Document()

# ---- halaman A4 + margin ----
sec = doc.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(0.7)

# ---- font default ----
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
for i in range(1, 4):
    try:
        doc.styles[f"Heading {i}"].font.color.rgb = ACCENT
    except Exception:
        pass


# --------------------------------------------------------------------------- #
#  Helper
# --------------------------------------------------------------------------- #
def _runs(p, text):
    """Parse **bold** dan `code` jadi run."""
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0xB0, 0x30, 0x60)
        else:
            p.add_run(part)


def h(text, level=1):
    doc.add_heading(text, level=level)


def para(text="", bullet=False):
    p = doc.add_paragraph(style="List Bullet" if bullet else None)
    _runs(p, text)
    return p


def shade(p, fill="F3F4F6"):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def code(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(6)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    lines = text.strip("\n").split("\n")
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        r = p.add_run(line)
        r.font.name = "Consolas"; r.font.size = Pt(9)
    shade(p)
    return p


def callout(text, fill="FFF4CE"):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(8)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    _runs(p, text)
    shade(p, fill)
    return p


def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    try:
        t.style = "Light Grid Accent 1"
    except Exception:
        t.style = "Table Grid"
    for j, hd in enumerate(headers):
        c = t.rows[0].cells[j]
        c.paragraphs[0].clear()
        r = c.paragraphs[0].add_run(hd); r.bold = True
    for row in rows:
        cells = t.add_row().cells
        for j, val in enumerate(row):
            cells[j].paragraphs[0].clear()
            _runs(cells[j].paragraphs[0], str(val))
    doc.add_paragraph()
    return t


def image(name, caption=None):
    path = IMG / name
    w, h_ = PILImage.open(path).size
    ar = h_ / w
    if MAX_W * ar > MAX_H:
        doc.add_picture(str(path), height=Inches(MAX_H))
    else:
        doc.add_picture(str(path), width=Inches(MAX_W))
    doc.paragraphs[-1].alignment = CENTER
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = CENTER
        r = cp.add_run(caption); r.italic = True; r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)


# --------------------------------------------------------------------------- #
#  ISI DOKUMEN
# --------------------------------------------------------------------------- #
title = doc.add_heading("Pemahaman Menyeluruh — Cara Kode Ini Men-tuning Model", level=0)
title.alignment = CENTER
sub = doc.add_paragraph()
sub.alignment = CENTER
r = sub.add_run("Fine-tuning Faster R-CNN ResNet-50 + FPN untuk deteksi lingkaran embrio (emprio)")
r.italic = True; r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)

para("Dokumen ini menjawab kebingungan paling sering:")
para("**Kapan** file di folder `src/` itu dipanggil?", bullet=True)
para("**Tuning** itu membongkar arsitektur dalam model, atau bukan?", bullet=True)
para("**COCO** itu apa — cuma bisa untuk ResNet-50, atau bisa juga YOLO dll?", bullet=True)
para("Kalau saya disuruh **menulis ulang dari nol**, alurnya gimana?", bullet=True)

# ---- 0 ----
h("0. Tiga istilah yang SERING ketukar (paling penting)", 1)
para("Sebagian besar kebingungan datang dari mencampur 3 hal ini. Mereka berbeda:")
table(
    ["Istilah", "Analogi", "Contoh di proyek ini"],
    [
        ["**Arsitektur**", "Rangka / cetak biru otak (susunan layer)", "Faster R-CNN ResNet-50 + FPN"],
        ["**Bobot (weights)**", "Isi ingatan otak (jutaan angka hasil belajar)", "file .pth (160 MB)"],
        ["**Dataset**", "Buku pelajaran yang dipakai belajar", "COCO, dan dataset embrio kita"],
    ],
)
image("01_istilah.png", "Gambar 1. Hubungan Dataset, Arsitektur, dan Bobot.")
para("**Kesimpulan kunci:**")
para("**COCO bukan alat / bukan metode.** COCO = dataset (kumpulan ±120.000 foto berlabel).", bullet=True)
para("\"Bobot pretrained COCO\" = isi ingatan hasil arsitektur dilatih di COCO.", bullet=True)
para("Bobot **menempel ke satu arsitektur tertentu**. Bobot Faster R-CNN tidak bisa "
     "ditumpahkan ke YOLO — rangka otaknya beda. (Bahas di Bagian 4.)", bullet=True)

# ---- 1 ----
h("1. Apa itu \"tuning\" sebenarnya? (Membongkar atau tidak?)", 1)
callout("**Jawaban singkat: TIDAK membongkar arsitektur.** Kita pakai rangka & ingatan "
        "yang sudah ada, ganti ujungnya saja, lalu lanjut belajar sebentar.")
para("Analogi paling pas:")
para("Bayangkan kita butuh **dokter spesialis embrio**.")
para("**Training dari nol** = menyekolahkan bayi dari TK sampai jadi dokter (jutaan foto, "
     "berminggu-minggu, GPU besar). Mahal.", bullet=True)
para("**Fine-tuning (yang kita lakukan)** = merekrut **dokter umum berpengalaman** (sudah "
     "pintar lihat bentuk/tekstur — hasil belajar di COCO), lalu beri **kursus singkat embrio**. "
     "Ingatan umumnya dipertahankan; **formulir diagnosis** yang punya 91 kotak centang (kelas "
     "COCO) diganti formulir baru 3 kotak: background, cell, fragment.", bullet=True)
para("Jadi \"tuning\" = 3 tindakan, bukan membongkar-rakit ulang:")
image("02_tiga_tindakan.png", "Gambar 2. Tuning = bekukan + ganti kepala + latih ulang.")
para("Tidak ada \"embed baru\" atau \"bongkar arsitektur dalam\". Yang berubah cuma "
     "**satu layer terakhir diganti** dan **angka bobot digeser sedikit** lewat training.")

# ---- 2 ----
h("2. Anatomi model — isi \"otak\" Faster R-CNN", 1)
para("Faster R-CNN itu **detektor 2 tahap**. Kenali komponennya supaya paham bagian mana "
     "yang dibekukan/diganti:")
image("03_anatomi.png", "Gambar 3. Aliran data di dalam Faster R-CNN.")
para("Cara baca: gambar → backbone bikin \"ringkasan visual\" → FPN ratakan skala → RPN "
     "nebak *di mana* ada objek → ROI heads memutuskan *itu objek apa* + *kotaknya di mana*. "
     "**Kepala (box predictor)** = bagian ujung yang bilang \"ini cell / fragment / bukan apa-apa\". "
     "Inilah yang kita ganti.")

# ---- 3 ----
h("3. Bagian mana yang DIBEKUKAN, DILATIH, DIGANTI?", 1)
para("Ini inti \"tuning\". Tiga perlakuan berbeda:")
image("04_beku_latih_ganti.png", "Gambar 4. Tiga perlakuan pada komponen model.")
table(
    ["Perlakuan", "Bagian", "Alasan"],
    [
        ["Dibekukan", "ResNet stage 1–2",
         "Fitur dasar (garis, tepi, tekstur) sama untuk semua gambar. Sudah bagus dari COCO/ImageNet. Hemat VRAM + cegah overfitting."],
        ["Dilatih ulang", "stage 3–5, FPN, RPN, ROI box",
         "Fitur tingkat tinggi & cara mengusulkan kotak perlu menyesuaikan: objek embrio bulat, beda dari objek COCO."],
        ["Diganti baru", "Box predictor (kepala)",
         "COCO 91 kelas, kita butuh 3. Bentuk layer beda → wajib baru → bobot acak → dilatih dari nol."],
    ],
)
callout("Angka `trainable_backbone_layers=3` di kode = \"3 stage akhir ResNet boleh belajar, "
        "sisanya beku\".", "E7F1FF")

# ---- 4 ----
h("4. COCO itu apa, dan apakah cuma untuk ResNet-50? (YOLO gimana?)", 1)
para("Pertanyaan: *\"COCO bisa men-tuning ResNet-50 aja atau bisa ke model lain seperti YOLO? "
     "Apakah arsitektur dalamnya dibongkar?\"* — diluruskan pelan-pelan:")
h("a) COCO = dataset, bukan \"fungsi tuning\"", 2)
para("COCO (Common Objects in Context) = ±120.000 foto berlabel 80 kategori benda sehari-hari. "
     "Siapa pun bisa melatih model apa pun di COCO. Hasilnya = \"bobot pretrained COCO\".")
h("b) Bobot COCO menempel ke ARSITEKTUR tertentu", 2)
para("Tiap arsitektur menghasilkan **file bobot sendiri** saat dilatih di COCO:")
image("05_coco_arsitektur.png", "Gambar 5. Tiap arsitektur punya bobot COCO sendiri yang tidak saling tukar.")
callout("**Bobot Faster R-CNN tidak bisa dimasukkan ke YOLO**, dan sebaliknya. Rangkanya beda, "
        "jumlah & ukuran angkanya beda — seperti memasukkan ingatan kucing ke otak burung.")
h("c) TAPI konsep fine-tuning-nya sama untuk semua", 2)
para("YOLO juga **bisa di-fine-tune** dengan ide persis sama: ambil bobot YOLO-COCO, ganti "
     "kepala ke jumlah kelas kita, latih ulang. Bedanya: YOLO = detektor **1 tahap** (lebih cepat), "
     "Faster R-CNN = **2 tahap** (sering lebih teliti untuk objek kecil/padat). Kita pilih Faster "
     "R-CNN ResNet-50 karena ramah VRAM 4 GB & teliti untuk sel embrio yang banyak & berdempet.")
h("d) \"Apakah arsitektur dalamnya dibongkar?\"", 2)
para("**Tidak.** Baik di sini maupun di YOLO, kita tidak menambah/hapus layer konvolusi. Kita hanya: "
     "(1) memuat arsitektur + bobot apa adanya, (2) **menukar layer kepala paling ujung** "
     "(karena jumlah kelas beda), (3) melatih ulang. Membongkar arsitektur dalam (ganti backbone, "
     "tambah layer) itu hal lain bernama **modifikasi arsitektur** — bukan yang kita lakukan.")

# ---- 5 ----
h("5. KAPAN tiap file src/ dipanggil?", 1)
para("Kuncinya: file di `src/` itu **bukan program yang dijalankan sendiri**. Mereka **\"suku "
     "cadang\" (modul)** yang di-`import` lalu dipanggil oleh program utama (`train.py` / `predict.py`).")
callout("Analogi: `train.py` itu **koki**. File `src/` itu **alat dapur** (pisau, wajan, kompor). "
        "Koki memanggil alat saat dibutuhkan; pisau tidak masak sendiri.", "E7F1FF")
para("Diagram urutan **kapan** tiap file dipanggil saat `python train.py`:")
image("06_sequence.png", "Gambar 6. Urutan pemanggilan tiap file (sequence diagram).")
table(
    ["File src/", "Dipanggil saat...", "Berapa kali"],
    [
        ["transforms.py", "menyiapkan loader, lalu tiap gambar diambil", "tiap gambar"],
        ["dataset.py", "menyiapkan data, lalu tiap batch diminta", "tiap batch"],
        ["model.py", "**sekali di awal** — merakit + ganti kepala", "1×"],
        ["engine.py", "tiap epoch (train_one_epoch + evaluate)", "20× + 20×"],
        ["utils.py", "gabung batch (tiap batch) & simpan checkpoint (tiap epoch)", "sering"],
    ],
)

# ---- 6 ----
h("6. Alur eksekusi lengkap train.py", 1)
image("07_alur_train.png", "Gambar 7. Flowchart eksekusi train.py dari awal sampai selesai.")

# ---- 7 ----
h("7. Apa yang terjadi di SATU batch (inti \"belajar\")", 1)
para("Bagian di `engine.py:train_one_epoch` — diulang ratusan kali per epoch. Di sinilah bobot "
     "benar-benar bergeser:")
image("08_satu_batch.png", "Gambar 8. Siklus satu batch: forward → loss → backward → step.")
para("**Loss** = ukuran \"seberapa salah\" prediksi. Makin kecil makin bagus.", bullet=True)
para("**Gradien** = \"ke arah mana tiap bobot digeser supaya loss turun\".", bullet=True)
para("**optimizer.step()** = momen bobot benar-benar berubah. Inilah definisi fisik \"model belajar\".", bullet=True)
para("Di **epoch 1** ada **warmup**: LR dinaikkan pelan dari hampir 0, supaya kepala yang masih "
     "acak tidak langsung merusak ingatan COCO.", bullet=True)

# ---- 8 ----
h("8. \"Kalau saya disuruh menulis ULANG dari nol?\"", 1)
para("Resep mentalnya 7 langkah. Kalau paham ini, Anda bisa nulis ulang (bahkan untuk "
     "dataset/arsitektur lain):")
image("09_nulis_ulang.png", "Gambar 9. Tujuh langkah membangun pipeline fine-tuning.")
para("Versi kode super-ringkas (kerangka mental, bukan untuk dijalankan):")
code(
    "# 3. RAKIT MODEL - bagian transfer learning (paling penting)\n"
    "from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights\n"
    "from torchvision.models.detection.faster_rcnn import FastRCNNPredictor\n"
    "\n"
    "model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1)  # muat ingatan COCO\n"
    "in_features = model.roi_heads.box_predictor.cls_score.in_features                  # ukuran sambungan kepala\n"
    "model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=3)      # GANTI kepala -> 3 kelas\n"
    "\n"
    "# 5. LOOP TRAINING - inti belajar\n"
    "for epoch in range(EPOCHS):\n"
    "    for images, targets in train_loader:        # data dari Dataset\n"
    "        loss_dict = model(images, targets)      # forward - Faster R-CNN hitung loss sendiri\n"
    "        loss = sum(loss_dict.values())\n"
    "        loss.backward()                         # hitung gradien\n"
    "        optimizer.step()                        # geser bobot (belajar)\n"
    "        optimizer.zero_grad()\n"
    "    map50 = evaluate(model, val_loader)         # ukur kualitas\n"
    "    if map50 > best: save('best.pth')           # simpan yang terbaik"
)
para("Di proyek ini, **5 baris pertama** ada di src/model.py, **loop** ada di train.py + "
     "src/engine.py. Versi asli cuma menambah: AMP (hemat VRAM), warmup, grad-accum, clip, dan "
     "mAP gaya COCO. Tapi kerangkanya persis 7 langkah di atas.")
callout("**Ganti ke arsitektur lain (mis. YOLO)?** Hanya langkah 3 yang berubah (cara muat model "
        "& ganti kepala beda per-library). Langkah 1, 2, 5, 6, 7 idenya sama.", "E7F1FF")

# ---- 9 ----
h("9. Ringkasan satu layar", 1)
image("10_mindmap.png", "Gambar 10. Peta pikiran seluruh konsep.")
para("**Tiga kalimat penutup:**")
para("**COCO** memberi model \"ingatan awal\"; kita tidak membongkar otaknya, hanya mengganti "
     "formulir keputusan (kepala) dari 91 → 3 kelas dan melatih ulang sebentar.", bullet=True)
para("File `src/` adalah suku cadang yang dipanggil `train.py` (koki) pada waktu tertentu — "
     "model.py sekali di awal, engine.py tiap epoch.", bullet=True)
para("Konsep yang sama berlaku untuk YOLO/arsitektur lain — yang berubah cuma cara memuat model "
     "& mengganti kepalanya.", bullet=True)

doc.save(str(OUT))
print(f"[OK] Tersimpan: {OUT}")
print(f"[i] Ukuran: {OUT.stat().st_size/1024:.0f} KB")
