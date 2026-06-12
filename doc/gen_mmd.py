# -*- coding: utf-8 -*-
"""Tulis 10 diagram Mermaid (ASCII-safe) ke doc/_src/NN.mmd untuk dirender mmdc."""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "_src"
SRC.mkdir(parents=True, exist_ok=True)

D = {}

D["01_istilah"] = """flowchart LR
    DATA["Dataset COCO<br/>(buku pelajaran)"] -->|dipakai melatih| TRAIN["proses training"]
    ARCH["Arsitektur<br/>(rangka otak)"] --> TRAIN
    TRAIN -->|menghasilkan| W["Bobot .pth<br/>(isi ingatan)"]
    W -->|dimuat ke| ARCH2["Arsitektur yang sama"]
"""

D["02_tiga_tindakan"] = """flowchart TD
    A["Model Faster R-CNN<br/>lengkap + bobot COCO"] --> B["1. BEKUKAN bagian awal<br/>ingatan dasar tidak rusak"]
    B --> C["2. GANTI kepala terakhir<br/>91 kelas menjadi 3 kelas"]
    C --> D["3. LATIH ULANG sebentar<br/>di data embrio"]
    D --> E["Model spesialis embrio"]
"""

D["03_anatomi"] = """flowchart TD
    IMG["Gambar masuk (resize 512)"] --> BB
    subgraph BACKBONE["BACKBONE - ResNet-50 (5 stage)"]
        BB["Ekstrak fitur:<br/>tepi - tekstur - bentuk - objek"]
    end
    BB --> FPN["FPN<br/>gabung fitur besar + kecil"]
    FPN --> RPN["TAHAP 1 - RPN<br/>usulkan ~1000 kotak kandidat"]
    RPN --> ROI
    FPN --> ROI
    subgraph ROIHEADS["TAHAP 2 - ROI Heads"]
        ROI["Untuk tiap kandidat"] --> H1["Box regressor<br/>rapikan posisi kotak"]
        ROI --> H2["Box predictor (KEPALA)<br/>ini kelas apa?"]
    end
    H1 --> OUT["OUTPUT: boxes + labels + scores"]
    H2 --> OUT
"""

D["04_beku_latih_ganti"] = """flowchart TD
    subgraph FROZEN["DIBEKUKAN - pakai bobot COCO apa adanya, TIDAK belajar"]
        F1["ResNet stage 1"]
        F2["ResNet stage 2"]
    end
    subgraph TUNED["DILATIH ULANG - mulai dari bobot COCO, digeser pelan"]
        T1["ResNet stage 3, 4, 5"]
        T2["FPN"]
        T3["RPN"]
        T4["ROI box regressor"]
    end
    subgraph NEW["DIGANTI BARU - bobot acak, belajar dari nol"]
        N1["Box predictor (kepala kelas) - 3 kelas"]
    end
"""

D["05_coco_arsitektur"] = """flowchart TD
    COCO["Dataset COCO"] --> A1["Faster R-CNN ResNet-50"] --> W1["bobot fasterrcnn coco .pth"]
    COCO --> A2["YOLOv8"] --> W2["bobot yolov8 coco .pt"]
    COCO --> A3["RetinaNet"] --> W3["bobot retinanet coco .pth"]
    W1 -.->|HANYA muat ke| A1
    W2 -.->|HANYA muat ke| A2
    W3 -.->|HANYA muat ke| A3
"""

D["06_sequence"] = """sequenceDiagram
    autonumber
    actor U as Terminal
    participant T as train.py
    participant C as config.py
    participant D as dataset.py
    participant Tr as transforms.py
    participant M as model.py
    participant E as engine.py
    participant Ut as utils.py
    U->>T: python train.py
    T->>C: import CONFIG (setelan)
    T->>Tr: build_transforms()
    T->>D: CocoDetectionDataset(...)
    T->>M: build_model() rakit + GANTI KEPALA
    loop SETIAP EPOCH (20x)
        T->>E: train_one_epoch(...)
        E->>D: ambil batch (via DataLoader)
        D->>Tr: augmentasi tiap gambar
        E->>Ut: collate_fn() gabung batch
        Note over E: forward, loss, backward, optimizer.step()
        T->>E: evaluate() hitung mAP
        T->>Ut: save_checkpoint() best.pth
    end
    T->>U: Selesai. mAP terbaik = ...
"""

D["07_alur_train"] = """flowchart TD
    START(["python train.py"]) --> ARGS["Baca argumen + CONFIG"]
    ARGS --> DEV{"GPU ada?"}
    DEV -->|ya| GPU["pakai CUDA + AMP"]
    DEV -->|tidak| CPU["pakai CPU (lambat)"]
    GPU --> DATA
    CPU --> DATA
    DATA["Buat Dataset + DataLoader"] --> MODEL["build_model()<br/>muat bobot COCO + ganti kepala 3 kelas"]
    MODEL --> OPT["optimizer SGD + scheduler + AMP"]
    OPT --> LOOP
    LOOP{"masih ada epoch?"} -->|ya| TRAIN["train_one_epoch()"]
    TRAIN --> LRSTEP["LR turun 10x tiap 8 epoch"]
    LRSTEP --> EVAL["evaluate() mAP di val"]
    EVAL --> BEST{"mAP terbaik?"}
    BEST -->|ya| SAVEBEST["simpan best.pth"]
    BEST -->|tidak| SAVELAST
    SAVEBEST --> SAVELAST["simpan last.pth"]
    SAVELAST --> LOOP
    LOOP -->|tidak| DONE(["Selesai - best.pth siap"])
"""

D["08_satu_batch"] = """flowchart TD
    B["1 batch (4 gambar + kotak asli)"] --> GPU["pindah ke GPU"]
    GPU --> FWD["FORWARD (AMP):<br/>model(gambar, target) hitung error"]
    FWD --> LOSS["loss = rpn_cls + rpn_box + roi_cls + roi_box"]
    LOSS --> CHK{"loss nan / inf?"}
    CHK -->|ya| SKIP["lewati batch"]
    CHK -->|tidak| BWD["BACKWARD: hitung gradien"]
    BWD --> CLIP["clip gradien max 5.0"]
    CLIP --> STEP["optimizer.step() - GESER BOBOT"]
    STEP --> ZERO["reset gradien"]
    ZERO --> NEXT["batch berikutnya"]
    SKIP --> NEXT
"""

D["09_nulis_ulang"] = """flowchart TD
    L1["1. SIAPKAN DATA<br/>gambar + label kotak (COCO)"] --> L2["2. BIKIN Dataset class<br/>kembalikan (image, target)"]
    L2 --> L3["3. RAKIT MODEL<br/>muat pretrained + ganti kepala"]
    L3 --> L4["4. PILIH optimizer + loss"]
    L4 --> L5["5. LOOP TRAINING<br/>forward, loss, backward, step"]
    L5 --> L6["6. EVALUASI<br/>ukur mAP di validasi"]
    L6 --> L7["7. SIMPAN checkpoint terbaik"]
"""

D["10_mindmap"] = """mindmap
  root((Tuning ResNet-50 untuk embrio))
    Konsep
      COCO adalah dataset
      Bobot menempel ke 1 arsitektur
      Tuning: pakai ulang + ganti kepala
      Tidak membongkar arsitektur
    Model
      Backbone ResNet-50
      FPN
      RPN
      Kepala diganti
    File
      config setelan
      dataset dan transforms
      model rakit + ganti kepala
      engine loop + mAP
      train.py ENTRY
      predict.py pakai hasil
    Belajar
      forward ke loss
      backward ke gradien
      optimizer.step geser bobot
"""

for name, txt in D.items():
    (SRC / f"{name}.mmd").write_text(txt, encoding="utf-8")
print(f"[OK] {len(D)} file .mmd ditulis ke {SRC}")
for name in D:
    print("  -", name)
