import os

import torch

class CheckpointManager:
    """
    Tracks the best validation loss seen so far and saves/loads the
    corresponding model checkpoint.
    """

    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.best_val_loss = float('inf')

        checkpoint_dir = os.path.dirname(checkpoint_path)
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)

    def maybe_save(self, epoch: int, epoch_loss: float, model, optimizer) -> bool:
        """Save a checkpoint if epoch_loss improves on the best seen so far."""
        if epoch_loss >= self.best_val_loss:
            return False

        self.best_val_loss = epoch_loss

        torch.save(
            {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': epoch_loss,
            },
            self.checkpoint_path,
        )
        print(f"Saved new best model checkpoint: {self.checkpoint_path}")
        return True

    def load_best(self, model, device):
        """Reload the best saved checkpoint's weight into model, if one exists."""

        if not os.path.isfile(self.checkpoint_path):
            return

        best_checkpoint = torch.load(self.checkpoint_path, map_location=device)
        model.load_state_dict(best_checkpoint["model_state_dict"])