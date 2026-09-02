import torch
from torch.utils.data import Dataset
from PIL import Image
from src.data.preprocessing import get_transform

class GalaxyDataset(Dataset):
    """
    Custom Pytorch Dataset for optical galaxy imagery.
    """

    def __init__(self, image_path, labels=None, is_training=True):
        self.image_path = image_path
        self.labels = labels
        self.transform = get_transform(is_training=is_training)


    def __len__(self):
        return len(self.image_path)


    def __getitem__(self, idx):
        img_path = self.image_path[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return image, label


        return image