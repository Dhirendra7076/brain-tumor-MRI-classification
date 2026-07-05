from PIL import Image

from configs.experiment_config import (
    DATASET_PATH,
    VALID_EXTENSIONS,
    RAW_DATASET_CLASSES,
)


def verify_dataset():

    print("=" * 70)
    print("DATASET VERIFICATION")
    print("=" * 70)

    # =================================================
    # Dataset Exists
    # =================================================

    exists = DATASET_PATH.exists()

    print(f"\nDataset Exists : {exists}")

    if not exists:
        return

    # =================================================
    # Class Folders
    # =================================================

    class_dirs = [
        d
        for d in DATASET_PATH.iterdir()
        if d.is_dir()
    ]

    print(f"Classes Found : {len(class_dirs)}")

    if len(class_dirs) != RAW_DATASET_CLASSES:
        print(
            f"WARNING : Expected "
            f"{RAW_DATASET_CLASSES} classes"
        )

    # =================================================
    # Verification Containers
    # =================================================

    empty_classes = []
    corrupted_images = []
    total_images = 0

    # =================================================
    # Scan Dataset
    # =================================================

    for class_dir in sorted(class_dirs):

        image_files = [
            f
            for f in class_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in VALID_EXTENSIONS
        ]

        if len(image_files) == 0:
            empty_classes.append(class_dir.name)

        for file in image_files:

            total_images += 1

            try:
                image = Image.open(file)
                image.verify()

            except Exception:
                corrupted_images.append(str(file))

    # =================================================
    # Results
    # =================================================

    print(f"\nTotal Images : {total_images}")
    print(f"Empty Classes : {len(empty_classes)}")
    print(f"Corrupted Images : {len(corrupted_images)}")

    # =================================================
    # Detailed Reports
    # =================================================

    if empty_classes:

        print("\nEmpty Class Folders")
        print("-" * 70)

        for folder in empty_classes:
            print(folder)

    if corrupted_images:

        print("\nCorrupted Images")
        print("-" * 70)

        for image in corrupted_images[:20]:
            print(image)


if __name__ == "__main__":
    verify_dataset()