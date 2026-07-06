from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)

from configs.experiment_config import (
    EXPERIMENT_NAME,
)


def save_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    fold,
):

    output_dir = (
        Path("outputs")
        / EXPERIMENT_NAME
        / "figures"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        normalize="true",
    )

    plt.figure(
        figsize=(16, 14)
    )

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar=True,
    )

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.title(
        f"Normalized Confusion Matrix (Fold {fold})"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / f"confusion_matrix_fold{fold}.png",
        dpi=300,
    )

    plt.close()


def save_classification_report(
    y_true,
    y_pred,
    class_names,
    fold,
):

    output_dir = (
        Path("outputs")
        / EXPERIMENT_NAME
        / "reports"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_dir
        / f"classification_report_fold{fold}.csv"
    )