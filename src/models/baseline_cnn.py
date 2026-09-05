import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights

class BaselineResNet34(nn.Module):
    """
    Baseline ResNet-34 architecture configured for Galaxy morphology classification
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        self.model = resnet34(weights=weights)

        # Replace final fully connected layer to match number of galaxy classes
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)


    def forward(self, x):
        return self.model(x)