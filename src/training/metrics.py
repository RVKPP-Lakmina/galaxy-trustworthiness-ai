class MetricTracker:
    """
    Accumulates loss and correct-prediction counts over the batches
    of a single phase (train or val), and expose running
    loss/accuracy at any point.
    """

    def __init__(self):
        self.running_loss = 0.0
        self.running_corrects = 0
        self.total_samples = 0

    def update(self, loss_value: float, corrects: int, batch_size: int):
        self.running_loss += loss_value * batch_size
        self.running_corrects += corrects
        self.total_samples += batch_size

    @property
    def loss(self) -> float:
        return self.running_loss / self.total_samples

    @property
    def accuracy(self) -> float:
        return self.running_corrects / self.total_samples
