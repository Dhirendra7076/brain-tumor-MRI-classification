import torch
from tqdm import tqdm


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(
        loader,
        leave=False,
    )

    for images, labels in pbar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels,
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        _, preds = torch.max(
            outputs,
            dim=1,
        )

        correct += (
            preds == labels
        ).sum().item()

        total += labels.size(0)

        pbar.set_postfix(
            loss=loss.item()
        )

    epoch_loss = (
        running_loss
        / total
    )

    epoch_acc = (
        correct
        / total
    )

    return (
        epoch_loss,
        epoch_acc,
    )