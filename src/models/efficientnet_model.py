import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class BaselineEfficientNet(nn.Module):
    """
    EfficientNet-B0 architecture configured for Galaxy morphology classification.
    Utilizes compound scaling to balance depth, width and resolution
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b0(weights=weights)

        # # Modify classifier final layer
        # in_features = self.model.classifier[1].in_features
        # self.model.classifier[1] = nn.Linear(in_features, num_classes)

        # EfficientNet's classifier is a Sequential block; final layer is at index 1
        self.num_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Identity()

    def forward(self, x):
        return self.model(x)