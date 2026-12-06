"""
Evaluation transforms for the deep models, kept free of heavy imports so the
serving code (src/serving) can use them without matplotlib or sklearn.
"""

from __future__ import annotations

from typing import Sequence

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Architectures trained WITHOUT ImageNet normalization.
NO_NORMALIZATION = {"custom_cnn"}


def eval_transform_for(arch: str, img_size: Sequence[int] = (224, 224)):
    """Evaluation transform matching how each architecture was trained."""
    from torchvision import transforms

    steps = [
        transforms.Resize(tuple(img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ]
    if arch.lower() not in NO_NORMALIZATION:
        steps.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(steps)
