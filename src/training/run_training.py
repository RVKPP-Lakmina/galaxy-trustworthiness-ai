import os
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import torch.optim as optim

# Import modules that I have built
from src.utils.seed import set_seed
from src.data.dataset_loader import GalaxyDataset
from src.models.baseline_cnn import BaselineResNet34
from src.training.isomax import IsoMaxPlusLossFirstPart, IsoMaxPlusLossSecondPart,IsoMaxModelWrapper
from src.training.train import train_model

def load_galaxy10_data(file_path="datasets/Galaxy10_DECals.h5"):
    # 1. Dynamically find the project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))  # Gets the src/training/ dir
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))  # Goes up 2 levels

    # 2. Create the absolute path
    absolute_file_path = os.path.join(project_root, file_path)

    print(f"Loading data from {absolute_file_path} (This might take a few seconds)...")
    with h5py.File(absolute_file_path, 'r') as f:
        images = np.array(f['images'])

        # NOTE: The official Galaxy10_DECals.h5 file uses the key 'ans' for labels, not 'labels'
        labels = np.array(f['ans'])

    print(f"Loaded {len(images)} images.")
    return images, labels

def main():
    # 1. Set deterministic seed for reproducibility
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load and split data
    images, labels = load_galaxy10_data()

    # 80% Training, 20% Validation split
    print("Splitting dataset into train and validation sets...")
    x_train, x_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # 3. Create datasets and Dataloader
    train_dataset = GalaxyDataset(x_train, y_train, is_training=True)
    val_dataset = GalaxyDataset(x_test, y_test, is_training=False)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=True, num_workers=0)

    # Format exactly as your generic Trainer expects
    dataloaders = {
        "train": train_loader,
        "val": val_loader
    }

    # 4. Initialize Model and IsoMaxPlus layers
    print("Initializing ResNet-34 Feature Extractor & IsoMaxPlus Loss...")
    feature_extractor = BaselineResNet34(pretrained=True).to(device)

    isomax_first_part = IsoMaxPlusLossFirstPart(
        num_features=feature_extractor.num_features,
        num_classes=10,
    ).to(device)

    # Combine them into a single wrapper model and move to GPU
    combined_model = IsoMaxModelWrapper(feature_extractor, isomax_first_part).to(device)

    criterion = IsoMaxPlusLossSecondPart().to(device)

    # Combine parameters of both the CNN and the IsoMax layer for the optimizer
    optimizer = optim.Adam(
        combined_model.parameters(),
        lr=0.001,
    )

    # Lowers the LR when val loss plateaus, so training doesn't bounce around the minimum late on
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=4,
        verbose=True,
    )

    epochs = 50

    print(f"\n--- Starting Training for {epochs} Epochs ---")

    trained_model, history = train_model(
        model=combined_model,
        dataloader=dataloaders,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=epochs,
        device=device,
        scheduler=scheduler,
    )

    print("\nTraining Complete! Best model saved to results/best_isomax_resnet.pth")


if __name__ == "__main__":
    main()
