"""Training: seed, one epoch, evaluation, and fit() for one model + one seed."""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from . import config as C
from .data import get_loaders
from .models import build_model


def set_seed(seed):
    """Same seed -> same initial weights, dropout, augmentation and shuffle order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_name(model_name, seed):
    return f"{model_name}_seed{seed}"


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()                        # dropout ON
    total_loss, correct, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()                         # dropout OFF
    total_loss, correct, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc="val", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def is_done(model_name, seed, epochs=C.EPOCHS):
    """True if this run already finished all epochs (lets you continue after a disconnect)."""
    path = C.RESULTS_DIR / f"{run_name(model_name, seed)}_history.csv"
    return path.exists() and len(pd.read_csv(path)) >= epochs


def fit(model_name, seed, epochs=C.EPOCHS, device=None):
    """Train one model with one seed. Saves the best checkpoint and the history to Drive."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    name = run_name(model_name, seed)
    print(f"\n=== {name} on {device} ===")

    set_seed(seed)                       # before the model and loaders are created
    loaders = get_loaders(("train", "val"))
    model = build_model(model_name).to(device)

    loss_fn = nn.CrossEntropyLoss()      # no label smoothing (defence sheet row 11)
    optimizer = torch.optim.SGD([
        {"params": model.backbone.parameters(), "lr": C.LR_BACKBONE},
        {"params": model.head.parameters(), "lr": C.LR_HEAD},
    ], momentum=C.MOMENTUM)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc, history = -1.0, []
    for epoch in range(1, epochs + 1):
        tl, ta = train_one_epoch(model, loaders["train"], loss_fn, optimizer, device)
        vl, va = evaluate(model, loaders["val"], loss_fn, device)
        scheduler.step()                 # once per epoch

        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta,
                        "val_loss": vl, "val_acc": va})
        saved = ""
        if va > best_acc:                # model chosen on validation, never on test
            best_acc = va
            torch.save(model.state_dict(), C.MODELS_DIR / f"{name}.pt")
            saved = "  * saved"
        print(f"{name} | epoch {epoch:2d}/{epochs} | train {tl:.4f} {ta:.2%} | "
              f"val {vl:.4f} {va:.2%}{saved}")

        # written every epoch, so a Colab disconnect keeps the finished epochs
        pd.DataFrame(history).to_csv(C.RESULTS_DIR / f"{name}_history.csv", index=False)

    print(f"best val acc {best_acc:.2%}")
    return best_acc
