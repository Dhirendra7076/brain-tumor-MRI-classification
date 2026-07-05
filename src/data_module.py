from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
)

from torch.utils.data import (
    DataLoader,
    Subset,
)

import torch

from configs.experiment_config import (
    RANDOM_SEED,
)

from src.dataset import (
    BrainTumorDataset,
)

from src.preprocessing import (
    get_train_transforms,
    get_val_transforms,
)


class BrainTumorDataModule:
    def __init__(
        self,
        dataset_path,
        batch_size=32,
        num_workers=0,
    ):
        self.dataset_path = dataset_path
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_indices = None
        self.test_indices = None

    # =====================================================
    # Create Stratified Train/Test Split
    # =====================================================
    def prepare_data(self):

        dataset = BrainTumorDataset(
            self.dataset_path,
            transform=None,
        )

        indices = list(range(len(dataset)))
        labels = dataset.labels

        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.15,
            random_state=RANDOM_SEED,
            stratify=labels,
        )

        self.train_indices = train_idx
        self.test_indices = test_idx

        return dataset

    # =====================================================
    # Generate 5-Fold Stratified CV Splits
    # =====================================================
    def get_cv_splits(
        self,
        dataset,
    ):

        train_labels = [
            dataset.labels[i]
            for i in self.train_indices
        ]

        skf = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_SEED,
        )

        for fold, (
            train_fold_idx,
            val_fold_idx,
        ) in enumerate(
            skf.split(
                self.train_indices,
                train_labels,
            )
        ):

            train_indices = [
                self.train_indices[i]
                for i in train_fold_idx
            ]

            val_indices = [
                self.train_indices[i]
                for i in val_fold_idx
            ]

            yield (
                fold,
                train_indices,
                val_indices,
            )

    # =====================================================
    # Create DataLoaders
    # =====================================================
    def get_dataloaders(
        self,
        train_indices,
        val_indices,
    ):

        # Separate datasets so transforms remain independent
        train_dataset = BrainTumorDataset(
            self.dataset_path,
            transform=get_train_transforms(),
        )

        val_dataset = BrainTumorDataset(
            self.dataset_path,
            transform=get_val_transforms(),
        )

        train_subset = Subset(
            train_dataset,
            train_indices,
        )

        val_subset = Subset(
            val_dataset,
            val_indices,
        )

        train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        return (
            train_loader,
            val_loader,
        )

    # =====================================================
    # Create Final Test Loader
    # =====================================================
    def get_test_loader(self):

        test_dataset = BrainTumorDataset(
            self.dataset_path,
            transform=get_val_transforms(),
        )

        test_subset = Subset(
            test_dataset,
            self.test_indices,
        )

        test_loader = DataLoader(
            test_subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        return test_loader