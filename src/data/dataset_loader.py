import torch
from torch.utils.data import Dataset
from PIL import Image
from src.data.preprocessing import get_transform


class GalaxyDataset(Dataset):
    """
    Custom PyTorch Dataset for Galaxy10 DECaLS HDF5 data.
    Reads directly from numpy arrays loaded into memory.
    """

    def __init__(self, images_array, labels_array, is_training=True):
        self.images = images_array
        self.labels = labels_array
        self.transform = get_transform(is_training=is_training)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 1. Get the numpy array for the specific image from memory
        img_np = self.images[idx]

        # 2. Convert the numpy array to a PIL Image (this replaces Image.open)
        image = Image.fromarray(img_np.astype('uint8'), 'RGB')

        # 3. Apply standard torchvision transformations/augmentations
        if self.transform is not None:
            image = self.transform(image)

        # 4. Get the label
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return image, label