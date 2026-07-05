import torch

from src.models.efficientnet_baseline import (
    EfficientNetBaseline,
)

model = EfficientNetBaseline(
    pretrained=True
)

print(model)

dummy = torch.randn(
    4,
    3,
    300,
    300,
)

outputs = model(dummy)

print(
    "\nOutput Shape:",
    outputs.shape
)