from PIL import Image
import pandas as pd

from configs.experiment_config import VALID_EXTENSIONS


def get_class_distribution(dataset_path):

    class_counts = {}

    for class_dir in sorted(dataset_path.iterdir()):

        if not class_dir.is_dir():
            continue

        count = sum(
            1
            for file in class_dir.iterdir()
            if file.is_file()
            and file.suffix.lower()
            in VALID_EXTENSIONS
        )

        class_counts[class_dir.name] = count

    return class_counts


def get_image_metadata(dataset_path):

    metadata = []

    for class_dir in sorted(dataset_path.iterdir()):

        if not class_dir.is_dir():
            continue

        for image_path in class_dir.iterdir():

            if (
                not image_path.is_file()
                or image_path.suffix.lower()
                not in VALID_EXTENSIONS
            ):
                continue

            try:

                image = Image.open(image_path)

                metadata.append(
                    {
                        "class_name": class_dir.name,
                        "file_name": image_path.name,
                        "width": image.width,
                        "height": image.height,
                        "mode": image.mode,
                    }
                )

            except Exception:
                continue

    return pd.DataFrame(metadata)