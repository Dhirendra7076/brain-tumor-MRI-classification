from pathlib import Path

import torch

from configs.experiment_config import (
    EXPERIMENT_NAME,
)


class CheckpointManager:

    def __init__(self):

        self.output_dir = (
            Path("outputs")
            / EXPERIMENT_NAME
            / "checkpoints"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.best_macro_f1 = -1.0

    # =====================================================
    # Save Best Model
    # =====================================================

    def save_best(
        self,
        model,
        optimizer,
        epoch,
        metrics,
        fold,
    ):

        current_macro_f1 = metrics["macro_f1"]

        if current_macro_f1 > self.best_macro_f1:

            self.best_macro_f1 = current_macro_f1

            checkpoint = {

                "epoch": epoch,

                "best_macro_f1": current_macro_f1,

                "metrics": metrics,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),
            }

            save_path = (
                self.output_dir
                / f"fold{fold}_best.pth"
            )

            torch.save(
                checkpoint,
                save_path,
            )

            print(
                f"\n✅ Best Model Saved "
                f"(Fold {fold})"
            )

            print(
                f"Macro F1 : "
                f"{current_macro_f1:.4f}"
            )

    # =====================================================
    # Reset Every Fold
    # =====================================================

    def reset(self):

        self.best_macro_f1 = -1.0

    # =====================================================
    # Load Checkpoint
    # =====================================================

    @staticmethod
    def load(
        checkpoint_path,
        model,
        optimizer=None,
        device="cpu",
    ):

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if optimizer is not None:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        return checkpoint