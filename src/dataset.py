from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from configs.experiment_config import (
    VALID_EXTENSIONS,
    EXPERIMENT_TYPE,
)


class BrainTumorDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        transform=None,
    ):
        self.dataset_path = Path(dataset_path)
        self.transform = transform

        self.image_paths = []
        self.labels = []

        self.class_mapping = {}
        self.idx_to_class = {}

        self._build_dataset()

    def _build_dataset(self):

        class_names = sorted(
            [
                d.name
                for d in self.dataset_path.iterdir()
                if d.is_dir()
            ]
        )

        # ============================
        # Determine final classes
        # ============================

        if EXPERIMENT_TYPE == "30_class":
            final_classes = class_names

        elif EXPERIMENT_TYPE == "10_class":
            final_classes = sorted(
                {
                    cls.rsplit(" ", 1)[0]
                    for cls in class_names
                }
            )

        else:
            raise ValueError(
                f"Unknown experiment: {EXPERIMENT_TYPE}"
            )

        self.class_mapping = {
            cls: idx
            for idx, cls in enumerate(final_classes)
        }

        self.idx_to_class = {
            idx: cls
            for cls, idx in self.class_mapping.items()
        }

        # ============================
        # Build samples
        # ============================

        for class_dir in sorted(
            self.dataset_path.iterdir()
        ):

            if not class_dir.is_dir():
                continue

            original_class = class_dir.name

            if EXPERIMENT_TYPE == "30_class":
                final_class = original_class
            else:
                final_class = original_class.rsplit(
                    " ", 1
                )[0]

            label = self.class_mapping[
                final_class
            ]

            for image_path in class_dir.iterdir():

                if (
                    image_path.is_file()
                    and image_path.suffix.lower()
                    in VALID_EXTENSIONS
                ):

                    self.image_paths.append(
                        image_path
                    )

                    self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        image_path = self.image_paths[idx]
        label = self.labels[idx]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label