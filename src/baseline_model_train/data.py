"""Everything about data: copying, the .npy cache, transforms, Dataset, DataLoaders."""

import shutil

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config as C


def prepare_data():
    """Run once per Colab session.

    1. Copy the HDF5 file and splits.npz from Drive to the Colab disk.
    2. Copy the images once into an uncompressed memory-mapped .npy file.
    Steps that are already done are skipped.
    """
    C.LOCAL_PATH.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for src, dst in [(C.DRIVE_H5, C.H5_FILE), (C.DRIVE_SPLITS, C.SPLITS_FILE)]:
        if not dst.exists():
            print(f"copying {src.name} from Drive ...")
            shutil.copy(src, dst)

    if C.NPY_FILE.exists():
        print("npy cache already exists")
        return

    print("building npy cache (a few minutes, once per session) ...")
    with h5py.File(C.H5_FILE, "r") as f:
        n = f["images"].shape[0]
        out = np.lib.format.open_memmap(C.NPY_FILE, mode="w+", dtype=np.uint8, shape=(n, 256, 256, 3))
        for start in range(0, n, 1000):          # 1000 images at a time, so RAM stays small
            out[start:start + 1000] = f["images"][start:start + 1000]
        out.flush()
    print("done")


def load_labels():
    """All 17,736 labels. Indices from splits.npz point into this array."""
    with h5py.File(C.H5_FILE, "r") as f:
        return f["ans"][:]


def load_splits():
    """train / val / test indices (0.262 arcsec/px images only, split with seed 42)."""
    s = np.load(C.SPLITS_FILE)
    return {k: s[k] for k in s.files}


def get_transforms():
    """train_tf has augmentation; val_tf (also used for test) does not."""
    train_tf = transforms.Compose([
        transforms.ToTensor(),                                  # uint8 HWC 0-255 -> float CHW 0-1
        transforms.Resize((C.IMAGE_SIZE, C.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),                         # galaxy type does not depend on orientation
        transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((C.IMAGE_SIZE, C.IMAGE_SIZE)),
        transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
    ])
    return train_tf, val_tf


class GalaxyDataset(Dataset):
    """Reads one image at a time from the .npy file on disk."""

    def __init__(self, labels, indices, transform):
        self.images = np.load(C.NPY_FILE, mmap_mode="r")   # stays on disk, not loaded into RAM
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]                    # position in the original file
        img = np.array(self.images[idx])         # only this image goes into RAM
        img = self.transform(img)
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return img, label


def get_loaders(split_names=("train", "val")):
    """DataLoaders for the requested splits. Only 'train' is shuffled and augmented."""
    labels = load_labels()
    splits = load_splits()
    train_tf, val_tf = get_transforms()

    loaders = {}
    for name in split_names:
        is_train = name == "train"
        ds = GalaxyDataset(labels, splits[name], train_tf if is_train else val_tf)
        loaders[name] = DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=is_train,
                                   num_workers=C.NUM_WORKERS)
    return loaders
