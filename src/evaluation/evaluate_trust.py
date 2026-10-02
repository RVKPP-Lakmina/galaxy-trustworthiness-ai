import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.training.run_training import load_galaxy10_data
from src.models.baseline_cnn import BaselineResNet34
from src.training.isomax import IsoMaxPlusLossFirstPart, IsoMaxModelWrapper
from src.data.dataset_loader import GalaxyDataset
from src.evaluation.classification_metrics import compute_classification_metrics

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating model on device: {device}")

    # 1. load validation data (Same split as training to ensure no data leakage)
    images, labels = load_galaxy10_data()
    _, x_test, _, y_test = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    val_dataset = GalaxyDataset(x_test, y_test, is_training=False)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

    # 2. Rebuild the exact model architecture
    feature_extractor = BaselineResNet34(pretrained=False)
    isomax_layer = IsoMaxPlusLossFirstPart(num_features=feature_extractor.num_features, num_classes=10)
    model = IsoMaxModelWrapper(feature_extractor, isomax_layer).to(device)

    # 3. Load the trained model weights
    checkpoint_path = os.path.join(os.path.dirname(__file__), "..", "..", "results", "best_model.pth")
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()

    all_preds = []
    all_targets = []
    all_distances = []


    print("Running evaluation on validation set...")
    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc="Evaluating"):
            images, targets = images.to(device), targets.to(device)

            # Forward pass through the model
            logits = model(images)

            # In IsoMax, logits are negative distances divided by temperature
            # Therefore, max logit = smallest distance = most confident class
            probs = torch.softmax(logits, dim=1)
            confidence, preds = torch.max(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_distances.extend((-logits.max(dim=1)[0]).cpu().numpy())


    results = compute_classification_metrics(all_targets, all_preds)

    print("\n--- Evaluation Results ---")
    print(f"Accuracy: {results['accuracy'] * 100:.2f}%")
    print(f"Macro-F1 Score: {results['f1_score'] * 100:.2f}%")

    # 5. Analyze Trustworthiness (IsoMax distance-based confidence)
    distances = np.array(all_distances)
    correct_mask = np.array(all_preds) == np.array(all_targets)

    avg_distance_correct = distances[correct_mask].mean()
    avg_distance_incorrect = distances[~correct_mask].mean()

    print("\n--- Trustworthiness Metrics (IsoMax Distance) ---")
    print("Lower distance means higher confidence.")
    print(f"Avg Distance for CORRECT predictions:   {avg_distance_correct:.4f}")
    print(f"Avg Distance for INCORRECT predictions: {avg_distance_incorrect:.4f}")

    if avg_distance_incorrect > avg_distance_correct:
        print("\nSUCCESS: The model is correctly showing higher distance (more uncertainty) when it makes mistakes!")
    else:
        print("\nWARNING: The model is overconfident when making mistakes.")

    import matplotlib.pyplot as plt
    import seaborn as sns

    # 6. Generate Trustworthiness Histogram for the Thesis/Report
    print("\nGenerating Trustworthiness Histogram...")
    plt.figure(figsize=(10, 6))
    
    # Plot Correct vs Incorrect distributions
    sns.histplot(distances[correct_mask], color='green', label='Correct Predictions', kde=True, stat="density", alpha=0.5, bins=50)
    sns.histplot(distances[~correct_mask], color='red', label='Incorrect Predictions', kde=True, stat="density", alpha=0.5, bins=50)
    
    # Draw a hypothetical Triage Threshold line right in the middle
    plt.axvline(x=1.45, color='black', linestyle='--', linewidth=2, label='Proposed Triage Threshold')
    
    plt.title('ASTRO-TRUST: IsoMax Distance Separation (ResNet-34)')
    plt.xlabel('IsoMax Distance (Higher = More Uncertain)')
    plt.ylabel('Density')
    plt.legend()
    
    # Save it to the results folder
    plot_path = os.path.join(os.path.dirname(__file__), "..", "..", "results", "trust_histogram.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    evaluate_model()