import random, numpy as np,os
import torch


def set_seed(seed: int = 42):
    """Sets random seeds for complete reproducibility across multiple runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Ensure deterministic behavior in pytorch convolutions
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True