"""
One loader for every PyTorch checkpoint used in the project (evaluation,
registration and serving), whatever way it was saved on Colab.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.logger import get_logger

logger = get_logger(__name__)


def read_checkpoint(path: Path | str) -> Any:
    """Loads a checkpoint on CPU, preferring the safe `weights_only=True`."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        logger.warning("weights_only=True failed for %s (%s); loading it as a trusted file.", Path(path).name, e)
        return torch.load(path, map_location="cpu", weights_only=False)


def extract_state_dict(checkpoint: Any, state_dict_key: str | None = None) -> dict[str, torch.Tensor]:
    """
    Accepts a bare state_dict or a training dict ('model_state_dict' or `state_dict_key`).
    Strips the 'module.' prefix left by DataParallel.
    """
    if state_dict_key:
        state_dict = checkpoint[state_dict_key]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def load_weights(
    model: nn.Module, path: Path | str, state_dict_key: str | None = None
) -> nn.Module:
    """Loads the checkpoint at `path` into `model` (on CPU) and puts it in eval mode."""
    model.load_state_dict(extract_state_dict(read_checkpoint(path), state_dict_key))
    return model.eval()
