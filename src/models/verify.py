"""
Sanity-checks the raw baseline model architectures before they're
wired into the training loop: verifies each produces the expected
output shape on a dummy input batch, and reports any that error out
(e.g. a missing forward()) instead of crashing on the first one.
"""

import torch
from baseline_cnn import BaselineResNet34
from vgg_model import BaselineVGG16
from efficientnet_model import BaselineEfficientNet
from src.training.isomax import IsoMaxPlusLossFirstPart

class  ModelSanityCheck:
    """
    Runs a forward-pass sanity check on each baseline model against
    dummy input batch confirming the output shape is (batch_size, num_classes).
    """

    def __init__(
            self,
            num_classes: int = 10,
            batch_size: int = 4,
            image_size: int = 224
            ):
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.dummy_input = torch.randn(batch_size, 3, image_size, image_size)

        # Registry of  models to check -- add new baselines here
        self.models = {
            "ResNet-34": BaselineResNet34,
            "VGG-16": BaselineVGG16,
            "EfficientNet": BaselineEfficientNet,
        }

    def run(self) -> dict:
        """
        Check every registered model; return {name: passed}.
        """
        print("Running Sanity check on Raw Models...")
        print(f"Input shape: {tuple(self.dummy_input.shape)}\n")

        results = {
            name: self._check_model(name, model_cls)
            for name, model_cls in self.models.items()
        }

        self._print_summary(results)

        return results

    def _check_model(self, name: str, model_cls) -> bool:
        expected_logit_shape = (self.batch_size, self.num_classes)

        try:
            # 1. Initialize Feature Extractor (pretrained=False is faster for testing)
            model = model_cls(pretrained=False)
            model.eval() # pure shape check -- no dropout/grad needed

            # 2. Get the expected feature dimension (e.g., 512, 4096, 1280)
            num_features = model.num_features
            expected_feature_shape = (self.batch_size, num_features)

            # 3. Initialize IsoMaxPlus layer
            isomax_layer = IsoMaxPlusLossFirstPart(
                num_features=num_features,
                num_classes=self.num_classes,
            )

            with torch.no_grad():
                # Forward pass through CNN
                features = model(self.dummy_input)
                features_passed = tuple(features.shape) == expected_feature_shape

                # Forward pass through IsoMaxPlus
                logits = isomax_layer(features)
                logits_passed = tuple(logits.shape) == expected_logit_shape

            passed = features_passed and logits_passed
            status = "PASS" if passed else "FAIL"

            print(
                f"[{status}] {name} | " 
                f" Features: {tuple(features.shape)} - (Expected: {expected_feature_shape}) | "
                f"Logits: {tuple(logits.shape)} - (Expected: {expected_logit_shape})"
            )

            return passed

        except Exception as exc:
            print(f"[ERROR] {name} raised an exception: {exc}")

            return False

    @staticmethod
    def _print_summary(results: dict):
        print()
        if all(results.values()):
            print(
                "All raw models verified successfully! "
                "Ready for loss function integration"
            )
            return

        failed = [name for name, passed in results.items() if not passed]
        raise AssertionError(f"Sanity check failed for: {''.join(failed)}")

if __name__ == "__main__":
    ModelSanityCheck(num_classes=10).run()