"""All settings in one place.

Every notebook and every model reads its numbers from here, so ResNet-34 and
EfficientNet-B0 are always trained with exactly the same data, normalisation
and training settings. Change a value here, not inside the code.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
# Google Drive: permanent. Models and results are saved here.
DRIVE_PATH = Path("/content/drive/MyDrive/Colab Notebooks/galaxy-trustworthiness-ai")
DRIVE_H5 = DRIVE_PATH / "raw_data" / "Galaxy10_DECals.h5"
DRIVE_SPLITS = DRIVE_PATH / "splited_data" / "splits.npz"
MODELS_DIR = DRIVE_PATH / "models"
RESULTS_DIR = DRIVE_PATH / "results"

# Colab local disk: fast, but deleted when the runtime stops. Data is read from here.
LOCAL_PATH = Path("/content/local_data")
H5_FILE = LOCAL_PATH / "Galaxy10_DECals.h5"
SPLITS_FILE = LOCAL_PATH / "splits.npz"
NPY_FILE = LOCAL_PATH / "galaxy_images.npy"   # uncompressed copy of the images

# ---------------------------------------------------------------- data
NUM_CLASSES = 10
IMAGE_SIZE = 224                      # input size of the ImageNet pre-trained models
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # per-channel mean of ImageNet (0-1 scale)
IMAGENET_STD = [0.229, 0.224, 0.225]   # per-channel std of ImageNet (0-1 scale)

# ---------------------------------------------------------------- training
BATCH_SIZE = 32
NUM_WORKERS = 2
EPOCHS = 20
LR_HEAD_FACTOR = 10.0   # LR_HEAD = LR_BACKBONE * LR_HEAD_FACTOR
LR_SWEEP = [0.001, 0.003, 0.01] # learning rates to sweep over
BEST_LR = { "resnet34": 0.001, "efficientnet_b0": 0.001 }   # best learning rates found by sweep
LR_BACKBONE = 0.001   # small: keep the pre-trained features
LR_HEAD = 0.01        # larger: the new layer starts from random weights
MOMENTUM = 0.9
DROPOUT = 0.3         # needed for MC Dropout

SEEDS = [0, 1, 2, 3, 4, 5]   # training seeds. The split always uses seed 42 (saved in splits.npz).
MODEL_NAMES = ["resnet34", "efficientnet_b0"]
