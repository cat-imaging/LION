# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Amarjith Sah
# =============================================================================
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


class WindowedError(nn.Module):
    """The error of ``x`` against ``target`` inside an intensity window
    ``(low, high)``, e.g. a CT window such as soft tissue, where the
    whole-image error is dominated by air and bone. A loss: lower is better.

    ``window``: ``(low, high)``, in the units of the images after
    ``to_units``; ``to_units``: a function applied to ``x`` and ``target``
    first (e.g. ``from_density_to_HU`` for images in g/cm^3), or None for
    images already in the units of the window; ``mode``: "clip" clips both
    images to the window and takes the error over all pixels, "mask" takes it
    over the pixels where ``target`` is inside the window only;
    ``error``: "rmse" (root mean squared error) or "mae" (mean absolute
    error). The error is in the units of the window.

    Measured datasets may not be in HU: set ``to_units`` or the window for
    the units of the dataset before comparing."""

    higher_is_better = False

    def __init__(
        self,
        window: tuple[float, float],
        to_units: Callable[[torch.Tensor], torch.Tensor] | None = None,
        mode: str = "clip",
        error: str = "rmse",
    ):
        super().__init__()
        low, high = window
        if not low < high:
            raise ValueError(
                f"window must be (low, high) with low < high, got {window}"
            )
        if mode not in ("clip", "mask"):
            raise ValueError(f"mode must be 'clip' or 'mask', got {mode}")
        if error not in ("rmse", "mae"):
            raise ValueError(f"error must be 'rmse' or 'mae', got {error}")
        self.window = (float(low), float(high))
        self.to_units = to_units
        self.mode = mode
        self.error = error

    def _error(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        low, high = self.window
        if self.to_units is not None:
            x, target = self.to_units(x), self.to_units(target)
        if self.mode == "clip":
            diff = x.clamp(low, high) - target.clamp(low, high)
        else:
            diff = (x - target)[(target >= low) & (target <= high)]
        if diff.numel() == 0:
            return torch.tensor(float("nan"))
        return diff.abs().mean() if self.error == "mae" else diff.pow(2).mean().sqrt()

    def forward(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        reduce: str | None = None,
        batched=True,
        data_range: float | None = None,
    ) -> torch.Tensor:
        """The windowed error of ``x`` against ``target`` (the same shape): one
        per sample if ``batched`` (the first axis), or their mean if ``reduce``
        is "mean". ``data_range`` is not used: the window sets the range."""
        if x.shape != target.shape:
            raise ValueError(
                f"x (shape {x.shape}) and target (shape {target.shape}) tensors must match to compare with WindowedError"
            )
        x, target = x.detach(), target.detach()
        if batched:
            vals = torch.stack([self._error(xi, ti) for xi, ti in zip(x, target)])
            if reduce is None:
                return vals
            elif reduce == "mean":
                return vals.mean()
            raise ValueError(
                f"expected one of 'mean' or None for parameter 'reduce', got {reduce}"
            )
        return self._error(x, target)
