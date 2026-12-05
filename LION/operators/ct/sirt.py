# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Charlie Shoebridge, Ander Biguri
# =============================================================================
from __future__ import annotations

from typing import Callable, Optional

import torch
from tqdm import trange

from LION.operators.ct._batching import (
    batched_reconstruction,
    call_callbacks,
    per_sample,
    sample_verbose,
)
from LION.operators.ct.ct_geometry import Geometry
from LION.operators.Operator import Operator

#: Row and column sums below this count as zero (tomosipo's ``epsilon``).
EPSILON = 1e-8


def sirt(
    sino: torch.Tensor,
    op: Operator | Geometry,
    num_iterations: int,
    min_constraint: Optional[float] = None,
    max_constraint: Optional[float] = None,
    x_init: Optional[torch.Tensor] = None,
    volume_mask: Optional[torch.Tensor] = None,
    projection_mask: Optional[torch.Tensor] = None,
    verbose: int = 1,
    callbacks: Optional[list[Callable]] = None,
) -> torch.Tensor:
    """SIRT reconstructions of ``sino``: batched (B, C, angles, detectors) or
    one (C, angles, detectors) sample, with ``num_iterations`` iterations of

        x <- x - C A^T (R (A x - y)),

    ``R`` and ``C`` the inverse row and column sums of ``A`` (``A(1)``,
    ``A^T(1)``). It is ts_algorithms' ``sirt``, in torch on the operator, so
    it works with any backend, on the sinogram's device.

    ``op``: the CT operator, or a Geometry to build it from.
    ``min_constraint``, ``max_constraint``: values clamped to at each
    iteration (None: not clamped). ``x_init``: the initial guess (zeros if
    None), one shared by all samples or one per sample. ``volume_mask``,
    ``projection_mask``: voxels and detector pixels that count (None: all).
    ``callbacks``: functions called as ``f(x, iteration)`` after every
    iteration; the iterations stop once one of them returns True.

    ``verbose``: 0, nothing shown; 1 (default), one progress bar (over the
    samples of a batch, or the iterations of one sample); 2, also the
    iterations of each sample of a batch.
    """
    callbacks = [] if callbacks is None else callbacks

    def recon_fn(op, sino_i, i):
        return _sirt_sample(
            op,
            sino_i,
            num_iterations,
            min_constraint,
            max_constraint,
            per_sample(x_init, op, i),
            volume_mask,
            projection_mask,
            sample_verbose(sino, verbose) >= 1,
            callbacks,
        )

    return batched_reconstruction(recon_fn, sino, op, verbose, "SIRT")


def _inverse_sums(sums: torch.Tensor) -> torch.Tensor:
    """1 / ``sums``, and 0 where they are below ``EPSILON``."""
    return torch.where(sums < EPSILON, torch.zeros_like(sums), 1 / sums)


@torch.no_grad()
def _sirt_sample(
    op,
    y,
    num_iterations,
    min_constraint,
    max_constraint,
    x_init,
    volume_mask,
    projection_mask,
    progress_bar,
    callbacks,
):
    device = y.device
    C = _inverse_sums(op.adjoint(torch.ones(op.range_shape, device=device)))
    R = _inverse_sums(op(torch.ones(op.domain_shape, device=device)))
    if x_init is None:
        x = torch.zeros(op.domain_shape, device=device)
    else:
        x = x_init.detach().clone().to(device)
    if volume_mask is not None:
        x = x * volume_mask
        C = C * volume_mask
    if projection_mask is not None:
        R = R * projection_mask
    for iteration in trange(num_iterations, disable=not progress_bar):
        x = x - C * op.adjoint(R * (op(x) - y))
        if min_constraint is not None or max_constraint is not None:
            x = x.clamp(min_constraint, max_constraint)
        if call_callbacks(callbacks, x, iteration):
            break
    return x
