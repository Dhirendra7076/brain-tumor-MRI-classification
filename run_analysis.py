from configs.experiment_config import DATASET_PATH
from src.dataset_analysis import (
    get_class_distribution,
    get_image_metadata,
)

print("=" * 70)
print("BRAIN TUMOR MRI DATASET ANALYSIS")
print("=" * 70)

# =====================================================
# Class Distribution
# =====================================================

distribution = get_class_distribution(DATASET_PATH)

counts = list(distribution.values())

print(f"\nTotal Classes : {len(distribution)}")
print(f"Total Images  : {sum(counts)}")

print("\nImages Per Class")
print("-" * 70)

for cls, count in sorted(
        distribution.items(),
        key=lambda x: x[1]
):
    print(f"{cls:<35} {count}")

# =====================================================
# Dataset Statistics
# =====================================================

print("\nDataset Statistics")
print("-" * 70)

print(f"Minimum Images/Class : {min(counts)}")
print(f"Maximum Images/Class : {max(counts)}")
print(f"Average Images/Class : {sum(counts)/len(counts):.2f}")

# =====================================================
# Metadata
# =====================================================

metadata = get_image_metadata(DATASET_PATH)

print("\nImage Modes")
print("-" * 70)
print(metadata["mode"].value_counts())

print("\nUnique Resolutions")
print("-" * 70)

resolution_counts = (
    metadata[["width", "height"]]
    .value_counts()
)

print(resolution_counts.head(20))