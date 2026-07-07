from statistics import mean, stdev


class TrainingLogger:

    @staticmethod
    def line(length=70):
        print("=" * length)

    @staticmethod
    def section(title):
        print()
        print("=" * 70)
        print(title)
        print("=" * 70)

    @staticmethod
    def fold_start(fold, total_folds):
        TrainingLogger.section(
            f"FOLD {fold}/{total_folds}"
        )

    @staticmethod
    def epoch_start(epoch, total_epochs):
        print()
        print("-" * 70)
        print(f"Epoch {epoch}/{total_epochs}")
        print("-" * 70)

    @staticmethod
    def epoch_results(
        train_loss,
        train_acc,
        val_loss,
        metrics,
    ):

        print(f"Train Loss   : {train_loss:.4f}")
        print(f"Train Acc    : {train_acc:.4f}")
        print()

        print(f"Val Loss     : {val_loss:.4f}")
        print(f"Accuracy     : {metrics['accuracy']:.4f}")
        print(f"Precision    : {metrics['precision']:.4f}")
        print(f"Recall       : {metrics['recall']:.4f}")
        print(f"Macro F1     : {metrics['macro_f1']:.4f}")
        print(f"Weighted F1  : {metrics['weighted_f1']:.4f}")

    @staticmethod
    def best_model_saved(metrics):
        print()
        print("✅ Best Model Updated")
        print(
            f"Macro F1 : {metrics['macro_f1']:.4f}"
        )

    @staticmethod
    def fold_summary(fold, metrics):

        print()
        print("=" * 70)
        print(f"FOLD {fold} SUMMARY")
        print("=" * 70)

        print(f"Accuracy     : {metrics['accuracy']:.4f}")
        print(f"Precision    : {metrics['precision']:.4f}")
        print(f"Recall       : {metrics['recall']:.4f}")
        print(f"Macro F1     : {metrics['macro_f1']:.4f}")
        print(f"Weighted F1  : {metrics['weighted_f1']:.4f}")

    @staticmethod
    def final_summary(all_metrics):

        TrainingLogger.section(
            "FINAL CROSS VALIDATION RESULTS"
        )

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "macro_f1",
            "weighted_f1",
        ]

        for metric in metric_names:

            values = [
                fold_metrics[metric]
                for fold_metrics in all_metrics
            ]

            avg = mean(values)

            if len(values) > 1:
                std = stdev(values)
            else:
                std = 0.0

            print(
                f"{metric:<15}: "
                f"{avg:.4f} ± {std:.4f}"
            )

    @staticmethod
    def training_complete():

        print()
        print("=" * 70)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 70)