import torch
import torch.nn as nn
import torch.nn.functional as F


class IsoMaxPlusLossFirstPart(nn.Module):
    """
    Replaces the final linear classification layer.
    Computes distance-based logits instead of dot-product logits.
    """

    def __init__(self, num_features, num_classes=10, temperature=1.0, prototype_init="normal"):
        super(IsoMaxPlusLossFirstPart, self).__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.temperature = temperature

        # Learnable prototypes for each class
        self.prototypes = nn.Parameter(torch.Tensor(num_classes, num_features))
        # Zero init is degenerate: normalize(0) = 0, so every class starts equidistant
        # and the gradient through F.normalize blows up (~1/eps). IsoMax+ uses N(0, 1).
        if prototype_init == "zero":
            nn.init.constant_(self.prototypes, 0.0)
        else:
            nn.init.normal_(self.prototypes, mean=0.0, std=1.0)

        # Distance multiplier
        self.distance_multiplier = nn.Parameter(torch.Tensor(1))
        nn.init.constant_(self.distance_multiplier, 1.0)

    def forward(self, features):
        # Normalize features and prototypes
        features_norm = F.normalize(features, p=2, dim=1)
        prototypes_norm = F.normalize(self.prototypes, p=2, dim=1)

        # Calculate pairwise Euclidean distance
        distances = torch.cdist(features_norm, prototypes_norm, p=2.0)

        # Convert distances to logits (closer distance = higher logit)
        logits = -self.distance_multiplier * distances

        return logits / self.temperature


class IsoMaxPlusLossSecondPart(nn.Module):
    """
    The actual loss function applied to the IsoMaxPlus logits.
    Standard CrossEntropy works perfectly on these distance-based logits.
    """

    def __init__(self, entropic_scale=10.0):
        super(IsoMaxPlusLossSecondPart, self).__init__()
        self.entropic_scale = entropic_scale
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        # Scale logits before applying cross-entropy to enforce margin
        scaled_logits = logits * self.entropic_scale

        return self.criterion(scaled_logits, targets)


class IsoMaxModelWrapper(nn.Module):
    """
    Wraps the CNN feature extractor and the IsoMaxPlus distance layer
    into a single model. This allows your generic Trainer to execute a
    single forward pass without needing to know about the separated architecture.
    """
    def __init__(self, feature_extractor, isomax_layer):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.isomax_layer = isomax_layer

    def forward(self, x):
        # 1. Extract raw features
        features = self.feature_extractor(x)
        # 2. Convert features to distance-based logits
        logits = self.isomax_layer(features)
        return logits