"""
Smoke test CEPAT di CPU untuk memvalidasi seluruh pipeline tanpa GPU dan tanpa
mengunduh bobot (pretrained=False). Menguji:
  data loader -> model -> forward/backward (loss) -> eval mAP -> save/load
  checkpoint -> prediksi + gambar lingkaran.

Pakai subset kecil & resolusi kecil agar selesai dalam ~1-2 menit di CPU.

Jalankan:  python smoke_test.py
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import functional as F

from config import CONFIG
from src.dataset import CocoDetectionDataset
from src.engine import evaluate, train_one_epoch
from src.model import build_model
from src.transforms import build_transforms
from src.utils import collate_fn, draw_predictions, save_checkpoint, set_seed

N_TRAIN = 4   # gambar untuk uji training
N_VAL = 3     # gambar untuk uji evaluasi
MIN_SIZE, MAX_SIZE = 320, 512   # kecil = cepat di CPU


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


def main():
    cfg = CONFIG
    cfg.ensure_dirs()
    set_seed(cfg.seed)
    device = torch.device("cpu")
    print(f"torch {torch.__version__} | device: {device} | kelas: {cfg.class_names}")

    step("1) Bangun dataset & data loader")
    train_full = CocoDetectionDataset(cfg.train_images, cfg.train_ann, build_transforms(True))
    val_full = CocoDetectionDataset(cfg.val_images, cfg.val_ann, build_transforms(False))
    print(f"full train={len(train_full)}  val={len(val_full)}")
    train_ds = Subset(train_full, list(range(N_TRAIN)))
    val_ds = Subset(val_full, list(range(N_VAL)))
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    imgs, tgts = next(iter(train_loader))
    print(f"contoh batch -> img {tuple(imgs[0].shape)} | #objek={tgts[0]['boxes'].shape[0]} | "
          f"labels={tgts[0]['labels'].tolist()[:10]}")
    assert imgs[0].dtype == torch.float32 and tgts[0]['boxes'].shape[1] == 4, "format batch salah"

    step("2) Bangun model Faster R-CNN ResNet-50 (pretrained=False, CPU)")
    model = build_model(num_classes=cfg.num_classes, pretrained=False,
                        trainable_backbone_layers=1, min_size=MIN_SIZE, max_size=MAX_SIZE).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model OK | parameter: {n_params/1e6:.1f} juta")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=5e-4)
    scaler = GradScaler("cuda", enabled=False)  # AMP off di CPU

    step("3) Training beberapa iterasi (forward + backward + loss)")
    t0 = time.time()
    loss = train_one_epoch(model, optimizer, train_loader, device, epoch=1, scaler=scaler,
                           grad_accum=2, clip_grad=5.0, use_amp=False, warmup=None)
    print(f"loss rata-rata = {loss:.4f}  ({time.time()-t0:.1f}s)")
    assert loss == loss and loss > 0, "loss tidak valid (nan/<=0)"

    step("4) Evaluasi mAP (gaya COCO, pure-python)")
    t0 = time.time()
    metrics = evaluate(model, val_loader, device, cfg.num_classes, use_amp=False)
    pretty = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
    print(f"metrics = {pretty}  ({time.time()-t0:.1f}s)")
    assert "map_50" in metrics, "evaluasi tidak mengembalikan mAP"

    step("5) Simpan + muat ulang checkpoint")
    ckpt_path = cfg.ckpt_dir / "smoke.pth"
    save_checkpoint(ckpt_path, model, optimizer, 1, metrics, {}, cfg.class_names)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model2 = build_model(num_classes=len(ckpt["class_names"]), pretrained=False,
                         min_size=MIN_SIZE, max_size=MAX_SIZE)
    model2.load_state_dict(ckpt["model"])
    print(f"checkpoint save+load OK -> {ckpt_path} | kelas tersimpan: {ckpt['class_names']}")

    step("6) Inferensi + gambar lingkaran pada 1 gambar val")
    model.eval()
    sample = sorted(Path(cfg.val_images).glob("*.jpg"))[0]
    image = Image.open(sample).convert("RGB")
    with torch.no_grad():
        out = model([F.to_tensor(image).to(device)])[0]
    # model belum dilatih -> ambil 5 deteksi skor tertinggi apa adanya
    boxes = out["boxes"][:5].cpu().tolist()
    labels = out["labels"][:5].cpu().tolist()
    scores = out["scores"][:5].cpu().tolist()
    vis = draw_predictions(image, boxes, labels, scores, ckpt["class_names"], draw_circle=True)
    vis_path = cfg.output_dir / "smoke_pred.jpg"
    vis.save(vis_path)
    print(f"inferensi+gambar OK -> {vis_path} ({len(boxes)} lingkaran digambar; skor masih acak krn belum dilatih)")

    print("\n[SMOKE TEST OK] Seluruh pipeline jalan benar di CPU.")
    print("Begitu CUDA selesai, jalankan training sebenarnya di GPU: python train.py")


if __name__ == "__main__":
    main()
