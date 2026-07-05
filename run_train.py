import torch
import torch.nn as nn
import torch.optim as optim

from configs.experiment_config import (
    DATASET_PATH,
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

    device = torch.device(
        DEVICE
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("FIRST TRAINING RUN")
    print("=" * 70)

    print(f"Device : {device}")

    data_module = BrainTumorDataModule(
        DATASET_PATH,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    dataset = data_module.prepare_data()

    (
        fold,
        train_idx,
        val_idx,
    ) = next(
        data_module.get_cv_splits(
            dataset
        )
    )

    train_loader, val_loader = (
        data_module.get_dataloaders(
            train_idx,
            val_idx,
        )
    )

    model = (
        EfficientNetBaseline(
            pretrained=True
        )
        .to(device)
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(NUM_EPOCHS):

        print(
            f"\nEpoch "
            f"{epoch + 1}/{NUM_EPOCHS}"
        )

        train_loss, train_acc = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
            )
        )

        val_loss, val_acc = (
            evaluate(
                model,
                val_loader,
                criterion,
                device,
            )
        )

        print(
            f"Train Loss : "
            f"{train_loss:.4f}"
        )

        print(
            f"Train Acc  : "
            f"{train_acc:.4f}"
        )

        print(
            f"Val Loss   : "
            f"{val_loss:.4f}"
        )

        print(
            f"Val Acc    : "
            f"{val_acc:.4f}"
        )


if __name__ == "__main__":
    main()