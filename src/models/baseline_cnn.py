import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights


class BaselineResNet34(nn.Module):
    """
    ResNet-34 configured as a feature extractor for IsoMaxPlus.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        self.model = resnet34(weights=weights)

        # Extract feature dimension (512 for ResNet-34)
        self.num_features = self.model.fc.in_features

        # Replace the final classification layer with an Identity layer
        self.model.fc = nn.Identity()

        # A dropout layer for Monte Carlo Dropout Uncertainty Estimation
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        # Outputs shape: [batch_size, 512]
        features = self.model(x)
        return self.dropout(features)