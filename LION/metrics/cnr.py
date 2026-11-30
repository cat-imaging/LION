# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Amarjith Sah
# =============================================================================
from __future__ import annotations

import torch
import torch.nn as nn


class CNR(nn.Module):
    """Contrast-to-noise ratio between two regions of an image: the absolute
    difference of the mean values in the region ``mask_a`` and in the region
    ``mask_b``, divided by the standard deviation in ``mask_b`` (the
    background, taken as the noise). A score: higher is better.

    ``mask_a``, ``mask_b``: boolean tensors of the image's shape (without the
    batch axis), or broadcastable to it. If the standard deviation in
    ``mask_b`` is 0, the ratio is infinite (or nan if the means are equal).

    The ratio is unchanged by a change of scale and offset of the image, but
    not by a nonlinear conversion (e.g. density to HU). Measured datasets are
    in the units of the scanner, which may differ from the HU of simulated
    ones: compare scores only between images in the same units."""

    higher_is_better = True

    def __init__(self, mask_a: torch.Tensor, mask_b: torch.Tensor):
        super().__init__()
        self.register_buffer("mask_a", torch.as_tensor(mask_a, dtype=torch.bool))
        self.register_buffer("mask_b", torch.as_tensor(mask_b, dtype=torch.bool))

    def _cnr(self, img: torch.Tensor) -> torch.Tensor:
        a = img[self.mask_a.expand_as(img)]
        b = img[self.mask_b.expand_as(img)]
        return (a.mean() - b.mean()).abs() / b.std(unbiased=False)

    def forward(
        self,
        x: torch.Tensor,
        target: torch.Tensor | None = None,
        reduce: str | None = None,
        batched=True,
        data_range: float | None = None,
    ) -> torch.Tensor:
        """The CNR of ``x``: one per sample if ``batched`` (the first axis), or
        their mean if ``reduce`` is "mean". ``target`` and ``data_range`` are
        not used: they are there so the metric can be called like PSNR and
        SSIM (e.g. by ``Evaluation``)."""
        x = x.detach()
        if batched:
            vals = torch.stack([self._cnr(xi) for xi in x])
            if reduce is None:
                return vals
            elif reduce == "mean":
                return vals.mean()
            raise ValueError(
                f"expected one of 'mean' or None for parameter 'reduce', got {reduce}"
            )
        return self._cnr(x)
