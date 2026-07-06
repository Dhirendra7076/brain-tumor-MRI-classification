import torch
from tqdm import tqdm

from src.metrics import (
    compute_metrics,
)


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_preds = []

    for images, labels in tqdm(
        loader,
        leave=False,
    ):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(
            outputs,
            labels,
        )

        running_loss += (
            loss.item()
            * images.size(0)
        )

        _, preds = torch.max(
            outputs,
            dim=1,
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_preds.extend(
            preds.cpu().numpy()
        )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = compute_metrics(
        all_labels,
        all_preds,
    )

    return (
        epoch_loss,
        metrics,
        all_labels,
        all_preds,
    )