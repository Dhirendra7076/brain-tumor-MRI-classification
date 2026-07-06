import torch
import torch.nn as nn
import torchvision.models as models

from configs.experiment_config import (
    NUM_CLASSES,
)


class EfficientNetBaseline(nn.Module):
    def __init__(
        self,
        dropout=0.3,
        pretrained=True,
    ):
        super().__init__()

        num_classes = NUM_CLASSES
        # ====================================
        # Load EfficientNetB3
        # ====================================

        if pretrained:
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

        # ====================================
        # Number of features
        # ====================================

        in_features = (
            self.backbone.classifier[1]
            .in_features
        )

        # ====================================
        # Replace classifier
        # ====================================

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(
                p=dropout
            ),
            nn.Linear(
                in_features,
                num_classes,
            ),
        )

    def forward(
        self,
        x,
    ):
        logits = self.backbone(x)
        return logits