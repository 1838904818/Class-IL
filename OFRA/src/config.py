"""
Global configuration — hyperparameters, paths, seeds.
Import this anywhere with: from src.config import *
"""
import random
import warnings
from pathlib import Path

import numpy as np
import torch

# Suppress noisy NaN warning from forgetting computation on first tasks
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cpu")

def seed_all(seed: int = SEED) -> None:
    """Seed Python random, numpy, and torch. Call at start of each run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------
HIDDEN = 128
BATCH_SIZE = 256
EPOCHS_PER_TASK = 8
LR = 1e-3

# CL method-specific
REPLAY_BUFFER_PER_CLASS = 200
EWC_LAMBDA = 5000.0
LWF_T = 2.0           # distillation temperature
LWF_ALPHA = 1.0       # distillation weight

# DP-Means clustering (paper contribution)
DPMEANS_LAMBDA = None  # auto-set from feature distance if None
DPMEANS_MAX_ITER = 20

# iCaRL
ICARL_T = 2.0
ICARL_USE_NME = True   # nearest-mean-of-exemplars classifier at inference

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# This file lives at src/config.py; project root is one level up.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Ensure result dirs exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Apply default seed at import time
# ---------------------------------------------------------------------------
seed_all(SEED)
