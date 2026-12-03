"""Model A: compact CNN. Model B: ImageNet MobileNetV2, frozen or partly fine-tuned."""
import torch.nn as nn
from torchvision import models


class CompactCNN(nn.Module):
    def __init__(self, n_classes=3, dropout=0.3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def mobilenet_v2(n_classes=3, unfreeze_last=0):
    """unfreeze_last=0 freezes the whole backbone; >0 unfreezes the top N feature blocks."""
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for p in m.features.parameters():
        p.requires_grad = False
    if unfreeze_last:
        for blk in m.features[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True
    m.classifier[1] = nn.Linear(m.last_channel, n_classes)
    return m


def build(name, n_classes=3):
    if name in ("cnn", "cnn_aug"):
        return CompactCNN(n_classes)
    if name == "mnv2_frozen":
        return mobilenet_v2(n_classes, 0)
    if name == "mnv2_finetune":
        return mobilenet_v2(n_classes, 4)
    raise ValueError(name)
