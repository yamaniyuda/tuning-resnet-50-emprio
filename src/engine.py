"""
Loop training (dengan AMP + warmup + grad accumulation) dan evaluasi mAP
(implementasi gaya COCO, pure-python tanpa pycocotools).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.amp import autocast
from tqdm import tqdm


# --------------------------------------------------------------------------- #
#  Training                                                                     #
# --------------------------------------------------------------------------- #
def warmup_lr_scheduler(optimizer, warmup_iters, warmup_factor=1e-3):
    def f(step):
        if step >= warmup_iters:
            return 1.0
        alpha = step / max(1, warmup_iters)
        return warmup_factor * (1 - alpha) + alpha

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def train_one_epoch(model, optimizer, loader, device, epoch, scaler,
                    grad_accum=1, clip_grad=5.0, use_amp=True, warmup=None):
    model.train()
    running = 0.0
    n = 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for i, (images, targets) in enumerate(pbar):
        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with autocast("cuda", enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            # lewati batch yang menghasilkan loss inf/nan (jaga-jaga AMP)
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss / grad_accum).backward()

        if (i + 1) % grad_accum == 0:
            if clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if warmup is not None:
                warmup.step()

        running += loss_value
        n += 1
        pbar.set_postfix(loss=f"{running / n:.4f}",
                         lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    return running / max(1, n)


# --------------------------------------------------------------------------- #
#  Evaluasi (mAP gaya COCO)                                                     #
# --------------------------------------------------------------------------- #
def _box_iou(boxes1, boxes2):
    """boxes: np.array[N,4] & [M,4] format xyxy -> IoU[N,M]."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    a1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    a2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = a1[:, None] + a2[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def _ap_101(recall, precision):
    """Average Precision gaya COCO: interpolasi 101 titik recall."""
    if len(recall) == 0:
        return 0.0
    rec_thr = np.linspace(0, 1, 101)
    # precision envelope (monoton menurun dari kanan)
    precision = np.concatenate([precision, [0.0]])
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    idx = np.searchsorted(recall, rec_thr, side="left")
    p = np.zeros_like(rec_thr)
    valid = idx < len(recall)
    p[valid] = precision[idx[valid]]
    return float(p.mean())


def _ap_per_class(preds, gts, iou_thr):
    """
    preds: list of (image_idx, score, box[4]) untuk satu kelas
    gts:   dict image_idx -> np.array[K,4] untuk satu kelas
    """
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return None  # kelas tidak ada di GT -> tidak dihitung

    if len(preds) == 0:
        return 0.0

    preds = sorted(preds, key=lambda x: -x[1])
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))

    for i, (img_idx, _score, box) in enumerate(preds):
        gboxes = gts.get(img_idx)
        if gboxes is None or len(gboxes) == 0:
            fp[i] = 1
            continue
        ious = _box_iou(np.array([box]), gboxes)[0]
        best = int(np.argmax(ious))
        if ious[best] >= iou_thr and not matched[img_idx][best]:
            tp[i] = 1
            matched[img_idx][best] = True
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.clip(tp_cum + fp_cum, 1e-9, None)
    return _ap_101(recall, precision)


@torch.no_grad()
def evaluate(model, loader, device, num_classes, use_amp=True):
    """Hitung mAP@0.5, mAP@0.75, dan mAP@[.5:.95] + AP per kelas pada IoU 0.5."""
    model.eval()
    # akumulasi prediksi & gt per kelas
    preds = {c: [] for c in range(1, num_classes)}     # label 1..num_classes-1
    gts = {c: {} for c in range(1, num_classes)}
    img_counter = 0

    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = [img.to(device, non_blocking=True) for img in images]
        with autocast("cuda", enabled=use_amp):
            outputs = model(images)

        for out, tgt in zip(outputs, targets):
            idx = img_counter
            img_counter += 1

            # ground-truth
            gboxes = tgt["boxes"].cpu().numpy()
            glabels = tgt["labels"].cpu().numpy()
            for c in range(1, num_classes):
                sel = glabels == c
                if sel.any():
                    gts[c][idx] = gboxes[sel]

            # prediksi
            pboxes = out["boxes"].cpu().numpy()
            plabels = out["labels"].cpu().numpy()
            pscores = out["scores"].cpu().numpy()
            for b, l, s in zip(pboxes, plabels, pscores):
                if 1 <= int(l) < num_classes:
                    preds[int(l)].append((idx, float(s), b))

    iou_thresholds = np.arange(0.5, 1.0, 0.05)
    per_class_ap50 = {}
    ap_by_iou = {round(t, 2): [] for t in iou_thresholds}

    for c in range(1, num_classes):
        for t in iou_thresholds:
            ap = _ap_per_class(preds[c], gts[c], float(t))
            if ap is not None:
                ap_by_iou[round(t, 2)].append(ap)
                if abs(t - 0.5) < 1e-6:
                    per_class_ap50[c] = ap

    map_50 = float(np.mean(ap_by_iou[0.5])) if ap_by_iou[0.5] else 0.0
    map_75 = float(np.mean(ap_by_iou[0.75])) if ap_by_iou[0.75] else 0.0
    all_aps = [ap for lst in ap_by_iou.values() for ap in lst]
    map_5095 = float(np.mean(all_aps)) if all_aps else 0.0

    return {
        "map_50": map_50,
        "map_75": map_75,
        "map_50_95": map_5095,
        "per_class_ap50": per_class_ap50,
    }
