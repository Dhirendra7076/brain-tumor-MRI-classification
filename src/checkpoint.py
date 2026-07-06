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

    def save_best(
        self,
        model,
        optimizer,
        epoch,
        metrics,
        fold,
    ):

        current_macro_f1 = (
            metrics["macro_f1"]
        )

        if current_macro_f1 > self.best_macro_f1:

            self.best_macro_f1 = current_macro_f1

            checkpoint = {

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "metrics":
                    metrics,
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
                f"\nBest model updated "
                f"(Fold {fold}) "
                f"Macro F1 = "
                f"{current_macro_f1:.4f}"
            )

    def reset(self):

        self.best_macro_f1 = -1.0