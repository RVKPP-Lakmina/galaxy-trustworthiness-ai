"""Backbone + Dropout/Linear head factory. Model input: float NCHW in [0,1] (ImageNet norm is inside)."""
import torch
import torch.nn as nn
import torchvision.models as tvm

BACKBONES = ("resnet34", "efficientnet_b0", "vgg16")
NUM_CLASSES = 10


class Net(nn.Module):
    def __init__(self, body, dim, target_layer, dropout, classes=NUM_CLASSES):
        super().__init__()
        self.body = body
        self.dim = dim
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, classes))
        self.target_layer = target_layer  # submodule of body (shared reference, not re-registered state)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def features(self, x):
        return self.body((x - self.mean) / self.std)

    def forward(self, x):
        return self.head(self.features(x))


def build_model(backbone: str, dropout: float = 0.3, pretrained: bool = True) -> Net:
    if backbone == "resnet34":
        m = tvm.resnet34(weights=tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Identity()
        return Net(m, 512, m.layer4[-1], dropout)
    if backbone == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        body = nn.Sequential(m.features, m.avgpool, nn.Flatten(1))
        return Net(body, 1280, m.features[-1], dropout)
    if backbone == "vgg16":
        m = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        body = nn.Sequential(m.features, m.avgpool, nn.Flatten(1), *list(m.classifier.children())[:-1])
        return Net(body, 4096, m.features[28], dropout)  # last conv layer
    raise ValueError(f"unknown backbone {backbone}; choose from {BACKBONES}")


def loss_fn():
    return nn.CrossEntropyLoss()
