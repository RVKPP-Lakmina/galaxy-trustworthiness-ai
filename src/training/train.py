from tqdm import tqdm

from src.utils.utility import define_device
from src.training.metrics import MetricTracker
from src.training.checkpoint import CheckpointManager
from src.training.batch import run_batch

class Trainer:
    """
    Generic trainer for ASTRO-TRUST baseline models.
    Orchestrates the epoch/phase loop; the actual per-batch step,
    metric tracking,and checkpointing live in batch.py, metrics.py,
    and checkpoint.py respectively.
    """

    def __init__(
            self,
            model,
            dataloader,
            criterion,
            optimizer,
            num_epochs: int = 10,
            device= None,
            checkpoint_path: str = "results/best_model.pth",
            scheduler=None,
    ):
        """
        Args:
            model: PyTorch model.
            dataloader: Dictionary containing "train" and "val" DataLoaders.
            criterion: Loss function.
            optimizer: PyTorch optimizer.
            num_epochs: Number of training epochs.
            device: Device to train on.
            checkpoint_path: Path for the best validation checkpoint.
            scheduler: Optional LR scheduler stepped on val loss each epoch
                (e.g. ReduceLROnPlateau).
        """

        self.dataloader = dataloader
        self.criterion = criterion
        self.optimizer = optimizer
        self.num_epochs = num_epochs
        self.scheduler = scheduler

        self.device = define_device(device)
        self.model = model.to(self.device)

        self.checkpoint = CheckpointManager(checkpoint_path=checkpoint_path)
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }


    def train(self):
        """Run the full training loop and return the model + history"""
        for epoch in range(self.num_epochs):
            print(f"Epoch [{epoch + 1}/{self.num_epochs}]")

            for phase in ["train", "val"]:
                epoch_loss, epoch_acc = self._run_phase(phase)

                self.history[f"{phase}_loss"].append(epoch_loss)
                self.history[f"{phase}_acc"].append(epoch_acc)

                if phase == "val":
                    self.checkpoint.maybe_save(
                        epoch=epoch, epoch_loss=epoch_loss, model=self.model, optimizer=self.optimizer
                    )

                    if self.scheduler is not None:
                        self.scheduler.step(epoch_loss)
        self.checkpoint.load_best(self.model, self.device)
        print("\n Training phase has been completed")

        return self.model, self.history


    def _run_phase(self, phase: str):
        self.model.train() if phase == "train" else self.model.eval()

        tracker = MetricTracker()
        progress_bar = tqdm(
            self.dataloader[phase],
            desc=f"{phase.capitalize()} Phase",
        )

        for inputs, labels in progress_bar:
            loss_value, corrects, batch_size = run_batch(
                self.model, self.criterion, self.optimizer,
                self.device, phase, inputs, labels,
            )

            tracker.update(loss_value, corrects, batch_size)

            progress_bar.set_postfix(loss=tracker.loss, acc=tracker.accuracy)

        print(
                f"{phase.capitalize()} ",
                f"Loss: {tracker.loss:.4f} ",
                f"Accuracy: {tracker.accuracy:.4f} ",
        )

        return tracker.loss, tracker.accuracy

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def train_model(
        model,
        dataloader,
        criterion,
        optimizer,
        num_epochs: int = 10,
        device= None,
        checkpoint_path: str = "results/best_model.pth",
        scheduler=None,
):
    """
    Backward-compatible functional entry point, in case other code
    still calls train_model(...) directly instead of instantiating
    Trainer itself
    """
    trainer =  Trainer(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=num_epochs,
        device=device,
        checkpoint_path=checkpoint_path,
        scheduler=scheduler,
    )

    return trainer.train()