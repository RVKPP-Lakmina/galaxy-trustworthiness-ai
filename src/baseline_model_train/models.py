"""The two models. Both have the same shape:

    backbone (pre-trained on ImageNet)  ->  head = Flatten -> Dropout(0.3) -> Linear(features -> 10)

Same names (backbone, head) in both, so the training code, the two learning
rates and MC Dropout work the same way for either model.
"""

import torch.nn as nn
from torchvision import models

from . import config as C


def make_head(in_features):
    return nn.Sequential(
        nn.Flatten(1),                  # [B, F, 1, 1] -> [B, F]
        nn.Dropout(p=C.DROPOUT),
        nn.Linear(in_features, C.NUM_CLASSES),
    )


class ResNet34Model(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet34(weights=weights)
        # every layer except the last one (fc, 1000 ImageNet classes); keeps avgpool
        self.backbone = nn.Sequential(*list(net.children())[:-1])   # output [B, 512, 1, 1]
        self.head = make_head(512)

    def forward(self, x):
        return self.head(self.backbone(x))


class EfficientNetB0Model(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        # torchvision's classifier is Dropout(0.2) + Linear(1280, 1000).
        # Replaced with our own head so both models use Dropout(0.3).
        self.backbone = nn.Sequential(net.features, net.avgpool)     # output [B, 1280, 1, 1]
        self.head = make_head(1280)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model(name, pretrained=True):
    if name == "resnet34":
        return ResNet34Model(pretrained)
    if name == "efficientnet_b0":
        return EfficientNetB0Model(pretrained)
    raise ValueError(f"unknown model: {name}")
