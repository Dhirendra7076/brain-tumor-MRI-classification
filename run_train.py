import torch
import torch.nn as nn
import torch.optim as optim

from configs.experiment_config import (
    DATASET_PATH,
    EXPERIMENT_NAME,
    EXPERIMENT_TYPE,
)

from configs.model_config import (
    BATCH_SIZE,
    NUM_WORKERS,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    DEVICE,
)

from src.data_module import (
    BrainTumorDataModule,
)

from src.models.efficientnet_baseline import (
    EfficientNetBaseline,
)

from src.train import (
    train_one_epoch,
)

from src.evaluate import (
    evaluate,
)


def main():

    # ======================================================
    # Device
    # ======================================================

    device = torch.device(DEVICE)

    print("=" * 70)
    print("BRAIN TUMOR MRI CLASSIFICATION")
    print("=" * 70)

    print(f"Experiment Name : {EXPERIMENT_NAME}")
    print(f"Experiment Type : {EXPERIMENT_TYPE}")
    print(f"Device          : {device}")

    # ======================================================
    # Data Module
    # ======================================================

    data_module = BrainTumorDataModule(
        dataset_path=DATASET_PATH,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    dataset = data_module.prepare_data()

    print(f"\nTotal Images : {len(dataset)}")
    print(f"Train Images : {len(data_module.train_indices)}")
    print(f"Test Images  : {len(data_module.test_indices)}")

    # ======================================================
    # First Fold
    # ======================================================

    fold, train_indices, val_indices = next(
        data_module.get_cv_splits(dataset)
    )

    print(f"\nRunning Fold : {fold + 1}")

    train_loader, val_loader = data_module.get_dataloaders(
        train_indices,
        val_indices,
    )

    # ======================================================
    # Model
    # ======================================================

    model = EfficientNetBaseline().to(device)

    # ======================================================
    # Loss
    # ======================================================

    criterion = nn.CrossEntropyLoss()

    # ======================================================
    # Optimizer
    # ======================================================

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ======================================================
    # Training Loop
    # ======================================================

    for epoch in range(NUM_EPOCHS):

        print("\n" + "=" * 60)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print("=" * 60)

        # -----------------------------------------
        # Train
        # -----------------------------------------

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        # -----------------------------------------
        # Validation
        # -----------------------------------------

        (
            val_loss,
            metrics,
            all_labels,
            all_predictions,
        ) = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        # -----------------------------------------
        # Results
        # -----------------------------------------

        print(f"Train Loss   : {train_loss:.4f}")
        print(f"Train Acc    : {train_acc:.4f}")

        print(f"Val Loss     : {val_loss:.4f}")

        print(f"Accuracy     : {metrics['accuracy']:.4f}")
        print(f"Precision    : {metrics['precision']:.4f}")
        print(f"Recall       : {metrics['recall']:.4f}")
        print(f"Macro F1     : {metrics['macro_f1']:.4f}")
        print(f"Weighted F1  : {metrics['weighted_f1']:.4f}")

    print("\n" + "=" * 70)
    print("Training Completed Successfully")
    print("=" * 70)


if __name__ == "__main__":
    main()