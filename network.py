"""Model builders."""
import torch.nn as nn
from torchvision import models


def build_mobilenet(n_classes):
    """MobileNetV2 pretrained on ImageNet, new classification head."""
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.last_channel, n_classes)
    return m


def build_yolo(weights):
    """YOLOv8 classification model (ultralytics)."""
    from ultralytics import YOLO
    return YOLO(weights)
