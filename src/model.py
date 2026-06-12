"""
Membangun model **segmentasi instans** Mask R-CNN dengan backbone ResNet-50 + FPN.

Bobot awal: pretrained pada COCO (backbone ResNet-50 pretrained ImageNet juga
sudah termasuk). DUA kepala diganti agar sesuai jumlah kelas dataset embrio
(background + cell + fragment = 3):
  - box predictor  (klasifikasi + regresi kotak)
  - mask predictor (mask piksel per objek -> kontur mengikuti bentuk sel)
"""
from __future__ import annotations

import torch
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


def build_model(
    num_classes: int,
    pretrained: bool = True,
    trainable_backbone_layers: int = 3,
    min_size: int = 512,
    max_size: int = 800,
) -> torch.nn.Module:
    """
    Args:
        num_classes: jumlah kelas TERMASUK background.
        pretrained:  pakai bobot COCO_V1.
        trainable_backbone_layers: 0..5, banyaknya layer backbone yang ikut dilatih.
        min_size/max_size: resolusi internal (resize otomatis di dalam model).
    """
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None

    model = maskrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=min_size,
        max_size=max_size,
    )

    # 1) Ganti kepala BOX (kelas + kotak) -> jumlah kelas dataset.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 2) Ganti kepala MASK (mask piksel per objek) -> jumlah kelas dataset.
    in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, hidden_layer, num_classes)

    return model
