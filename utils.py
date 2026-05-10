import os
import random
import numpy as np
import torch
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Device helpers  (CUDA > CPU only; TPU/XLA intentionally disabled)
# ---------------------------------------------------------------------------
# torch_geometric and RDKit rely on CUDA kernels and sparse operations
# which are NOT compatible with TPU/XLA.  Training must run on CUDA GPU.
# ---------------------------------------------------------------------------

def get_device(requested: str = 'auto'):
    """
    Return a torch.device with priority: cuda > cpu.

    TPU / XLA is intentionally disabled because torch_geometric's sparse
    operations and RDKit's CUDA kernels are not XLA-compatible.

    Parameters
    ----------
    requested : str
        'auto'  – pick the best available accelerator (CUDA > CPU)
        'cuda'  – use CUDA GPU (falls back to CPU if unavailable)
        'cpu'   – force CPU
    """
    req = requested.lower().strip()

    if req == 'cpu':
        logger.info("Device: CPU (explicitly requested)")
        return torch.device('cpu')

    if req in ('xla', 'tpu'):
        logger.warning(
            "XLA/TPU requested but disabled (torch_geometric is not "
            "XLA-compatible). Falling back to auto (CUDA > CPU)."
        )
        req = 'auto'

    if req == 'cuda':
        if torch.cuda.is_available():
            logger.info(f"Device: CUDA GPU ({torch.cuda.get_device_name(0)})")
            return torch.device('cuda')
        else:
            logger.warning("CUDA requested but not available, falling back to CPU")
            return torch.device('cpu')

    if torch.cuda.is_available():
        logger.info(f"Device (auto): CUDA GPU ({torch.cuda.get_device_name(0)})")
        return torch.device('cuda')

    logger.info("Device (auto): CPU")
    return torch.device('cpu')


def is_xla_device(device) -> bool:
    """Check whether *device* is an XLA / TPU device.  Always False now."""
    return False


def empty_accelerator_cache(device=None):
    """Free accelerator memory (CUDA only)."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed=42):
    """Set random seed for reproducibility.

    Note: cudnn.benchmark is set by train.py (not here) because the
    training pipeline controls the determinism vs speed trade-off.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Set random seed to {seed}")


def check_device():
    """Check and return available device (legacy wrapper around get_device)."""
    return get_device('auto')


def create_dirs(paths):
    """Create directories if they don't exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_config(config, save_path):
    """Save configuration to JSON file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    config_dict = {}
    for key, value in config.items():
        if isinstance(value, (list, dict, str, int, float, bool, type(None))):
            config_dict[key] = value
        else:
            config_dict[key] = str(value)

    with open(save_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    logger.info(f"Config saved to {save_path}")


def load_config(config_path):
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    logger.info(f"Config loaded from {config_path}")
    return config


def setup_logging(log_dir='logs', log_file=None):
    """Setup logging configuration."""
    os.makedirs(log_dir, exist_ok=True)

    if log_file is None:
        log_file = os.path.join(
            log_dir, f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return log_file


def get_model_summary(model):
    """Get a summary of model architecture."""
    summary = []
    summary.append("=" * 70)
    summary.append("MODEL ARCHITECTURE")
    summary.append("=" * 70)

    total_params = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf modules
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                summary.append(f"{name:50s} {params:>15,}")
                total_params += params

    summary.append("=" * 70)
    summary.append(f"Total Parameters: {total_params:,}")
    summary.append("=" * 70)

    return "\n".join(summary)
