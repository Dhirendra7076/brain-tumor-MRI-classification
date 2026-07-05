from pathlib import Path

# =====================================================
# Project Paths
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = Path(
    "C:/Users/Acer/.cache/kagglehub/datasets/"
    "fernando2rad/brain-tumor-mri-images-30-classes/"
    "versions/1"
)

# =====================================================
# Dataset Information
# =====================================================

# Raw dataset always contains 30 folders
RAW_DATASET_CLASSES = 30

# Experiment-specific classes
NUM_CLASSES_30 = 30
NUM_CLASSES_10 = 10

# Supported:
# "30_class"
# "10_class"
EXPERIMENT_TYPE = "30_class"

if EXPERIMENT_TYPE == "30_class":
    NUM_CLASSES = NUM_CLASSES_30
elif EXPERIMENT_TYPE == "10_class":
    NUM_CLASSES = NUM_CLASSES_10
else:
    raise ValueError(
        f"Invalid EXPERIMENT_TYPE: {EXPERIMENT_TYPE}"
    )

IMAGE_SIZE = 300
BATCH_SIZE = 16

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

NUM_EPOCHS = 3

NUM_WORKERS = 2

DEVICE = "cuda"

# =====================================================
# File Extensions
# =====================================================

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}

# =====================================================
# Reproducibility
# =====================================================

RANDOM_SEED = 42

# =====================================================
# Output Directories
# =====================================================

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)