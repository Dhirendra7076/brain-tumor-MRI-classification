import torch.nn as nn
import torchvision.models as models

from configs.experiment_config import (
    NUM_CLASSES,
)

from configs.model_config import (
    DROPOUT,
    PRETRAINED,
)


class EfficientNetBaseline(nn.Module):

    def __init__(self):

        super().__init__()

        if PRETRAINED:
            weights = (
                models.EfficientNet_B3_Weights.DEFAULT
            )
        else:
            weights = None

        self.backbone = (
            models.efficientnet_b3(
                weights=weights
            )
        )

        in_features = (
            self.backbone.classifier[1]
            .in_features
        )

        self.backbone.classifier = nn.Sequential(

            nn.Dropout(
                p=DROPOUT,
            ),

            nn.Linear(
                in_features,
                NUM_CLASSES,
            ),

        )

    def forward(
        self,
        x,
    ):

        return self.backbone(x)