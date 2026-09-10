import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

class BaselineVGG16(nn.Module):
    """
    VGG16 architecture configured for Galaxy morphology classification.
    Represents a deep linear convolutional stack without residual connections.
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = VGG16_Weights.DEFAULT if pretrained else None
        self.model = vgg16(weights=weights)

        # # Modify classifier final layer for our 10 galaxy classed
        # in_features = self.model.classifier[6].in_features
        # self.model.classifier[6] = nn.Linear(in_features, num_classes)

        # VGG's classifier is a Sequential block; the final linear layer is at index 6
        self.num_features = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Identity()

    def forward(self, x):
        return self.model(x)