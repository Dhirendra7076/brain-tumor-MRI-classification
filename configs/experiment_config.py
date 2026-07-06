from pathlib import Path

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = Path(
    "C:/Users/Acer/.cache/kagglehub/datasets/"
    "fernando2rad/brain-tumor-mri-images-30-classes/"
    "versions/1"
)

# ==========================================================
# Dataset
# ==========================================================

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

# ==========================================================
# Experiment
# ==========================================================

RANDOM_SEED = 42

NUM_CLASSES_30 = 30
NUM_CLASSES_10 = 10

# Options:
# "30_class"
# "10_class"

EXPERIMENT_TYPE = "30_class"

# Automatically choose number of classes

NUM_CLASSES = (
    NUM_CLASSES_30
    if EXPERIMENT_TYPE == "30_class"
    else NUM_CLASSES_10
)

# ==========================================================
# Experiment Name
# ==========================================================

# Will later become:
# baseline
# attention
# dcn

EXPERIMENT_NAME = "baseline"