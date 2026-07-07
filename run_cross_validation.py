import torch
import torch.nn as nn
import torch.optim as optim

from configs.experiment_config import (
    DATASET_PATH,
    EXPERIMENT_NAME,
    EXPERIMENT_TYPE,
)

from configs.model_config import (
    DEVICE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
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

from src.checkpoint import (
    CheckpointManager,
)

from src.logger import (
    TrainingLogger,
)


def main():

    device = torch.device(DEVICE)

    logger = TrainingLogger()

    checkpoint_manager = CheckpointManager()

    logger.section(
        "BRAIN TUMOR MRI CLASSIFICATION"
    )

    print(f"Experiment Name : {EXPERIMENT_NAME}")
    print(f"Experiment Type : {EXPERIMENT_TYPE}")
    print(f"Device          : {device}")

    # ======================================================
    # Data
    # ======================================================

    data_module = BrainTumorDataModule(
        dataset_path=DATASET_PATH,
    )

    dataset = data_module.prepare_data()

    print()
    print(f"Total Images : {len(dataset)}")
    print(f"Train Images : {len(data_module.train_indices)}")
    print(f"Test Images  : {len(data_module.test_indices)}")

    # ======================================================
    # Store metrics from every fold
    # ======================================================

    all_fold_metrics = []

    # ======================================================
    # 5 Fold Cross Validation
    # ======================================================

    for (
        fold,
        train_indices,
        val_indices,
    ) in data_module.get_cv_splits(dataset):

        logger.fold_start(
            fold,
            5,
        )

        checkpoint_manager.reset()

        # ------------------------------------------
        # Fresh Model
        # ------------------------------------------

        model = (
            EfficientNetBaseline()
            .to(device)
        )

        # ------------------------------------------
        # Optimizer
        # ------------------------------------------

        optimizer = optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        # ------------------------------------------
        # Loss
        # ------------------------------------------

        criterion = nn.CrossEntropyLoss()

        # ------------------------------------------
        # DataLoaders
        # ------------------------------------------

        train_loader, val_loader = (
            data_module.get_dataloaders(
                train_indices,
                val_indices,
            )
        )

        best_metrics = None

            # ======================================================
        # Training Loop
        # ======================================================

        for epoch in range(NUM_EPOCHS):

            logger.epoch_start(
                epoch + 1,
                NUM_EPOCHS,
            )

            # ------------------------------------------
            # Train
            # ------------------------------------------

            train_loss, train_acc = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )

            # ------------------------------------------
            # Validation
            # ------------------------------------------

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

            # ------------------------------------------
            # Print Results
            # ------------------------------------------

            logger.epoch_results(
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                metrics=metrics,
            )

            # ------------------------------------------
            # Save Best Model
            # ------------------------------------------

            previous_best = checkpoint_manager.best_macro_f1

            checkpoint_manager.save_best(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                metrics=metrics,
                fold=fold,
            )

            if checkpoint_manager.best_macro_f1 > previous_best:

                best_metrics = metrics.copy()

                logger.best_model_saved(
                    metrics,
                )

        # ======================================================
        # Fold Completed
        # ======================================================

        if best_metrics is None:
            best_metrics = metrics.copy()

        all_fold_metrics.append(
            best_metrics
        )

        logger.fold_summary(
            fold,
            best_metrics,
        )
            # ======================================================
    # Final Cross Validation Summary
    # ======================================================

    logger.final_summary(
        all_fold_metrics,
    )

    print()
    print("=" * 70)
    print("BEST RESULTS FROM EACH FOLD")
    print("=" * 70)

    for i, metrics in enumerate(
        all_fold_metrics,
        start=1,
    ):

        print()

        print(f"Fold {i}")

        print(
            f"Accuracy     : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Precision    : "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall       : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"Macro F1     : "
            f"{metrics['macro_f1']:.4f}"
        )

        print(
            f"Weighted F1  : "
            f"{metrics['weighted_f1']:.4f}"
        )

    logger.training_complete()


if __name__ == "__main__":

    main()