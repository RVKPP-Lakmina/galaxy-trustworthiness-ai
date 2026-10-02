"""
Short controlled runs to isolate why the IsoMax baseline never predicts some classes.

  --head linear   : ResNet-34 + nn.Linear, plain cross-entropy (softmax sanity check)
  --head isomax   : ResNet-34 + IsoMax+ head (--proto-init zero|normal)
  --lr-backbone / --lr-head : separate learning rates for backbone and head

Logs per-epoch loss/accuracy and per-class recall to results/logs/<tag>.json.

Example:
  uv run python -m src.training.debug_isomax --head linear --tag linear
  uv run python -m src.training.debug_isomax --head isomax --proto-init zero --lr-backbone 1e-3 --lr-head 1e-3 --tag isomax_old
  uv run python -m src.training.debug_isomax --head isomax --proto-init normal --lr-backbone 1e-4 --lr-head 1e-3 --tag isomax_fixed
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset_loader import GalaxyDataset
from src.evaluation.dataset_audit import CLASS_NAMES
from src.models.baseline_cnn import BaselineResNet34
from src.training.isomax import IsoMaxModelWrapper, IsoMaxPlusLossFirstPart, IsoMaxPlusLossSecondPart
from src.training.run_training import load_galaxy10_data
from src.utils.seed import set_seed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def build(head, proto_init, device):
    backbone = BaselineResNet34(pretrained=True)
    if head == "linear":
        model = nn.Sequential(backbone, nn.Linear(backbone.num_features, 10))
        return model.to(device), nn.CrossEntropyLoss().to(device), model[1]
    first = IsoMaxPlusLossFirstPart(backbone.num_features, 10, prototype_init=proto_init)
    model = IsoMaxModelWrapper(backbone, first)
    return model.to(device), IsoMaxPlusLossSecondPart().to(device), first


def run_epoch(model, criterion, loader, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    loss_sum, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, desc="train" if train else "val", leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            preds.append(out.argmax(1).cpu().numpy())
            targets.append(y.cpu().numpy())
    preds, targets = np.concatenate(preds), np.concatenate(targets)
    recall = [float((preds[targets == c] == c).mean()) for c in range(10)]
    return loss_sum / len(targets), float((preds == targets).mean()), recall, len(set(preds.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=["linear", "isomax"], required=True)
    ap.add_argument("--proto-init", choices=["zero", "normal"], default="normal")
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = load_galaxy10_data()
    x_tr, x_val, y_tr, y_val = train_test_split(images, labels, test_size=0.2, random_state=42, stratify=labels)
    del images
    train_loader = DataLoader(GalaxyDataset(x_tr, y_tr, True), batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(GalaxyDataset(x_val, y_val, False), batch_size=64, shuffle=False, num_workers=0)

    model, criterion, head = build(args.head, args.proto_init, device)
    head_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": list(head.parameters()), "lr": args.lr_head},
    ])

    history = {"args": vars(args), "epochs": []}
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, criterion, train_loader, device, optimizer)
        va_loss, va_acc, recall, n_pred = run_epoch(model, criterion, val_loader, device)
        history["epochs"].append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                                      val_loss=va_loss, val_acc=va_acc, val_recall=recall,
                                      n_classes_predicted=n_pred))
        print(f"[{args.tag}] epoch {epoch:2d} train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}  "
              f"classes predicted: {n_pred}/10  recall c4={recall[4]:.2f} c9={recall[9]:.2f} c0={recall[0]:.2f}",
              flush=True)

    print("\nFinal per-class recall:")
    for c in range(10):
        print(f"  {c} {CLASS_NAMES[c]:<26}{100 * recall[c]:5.1f}%")

    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "logs", f"{args.tag}.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
