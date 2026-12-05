# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
from __future__ import annotations

import math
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


def nag_ls(
    sino: torch.Tensor,
    op: Operator | Geometry,
    num_iterations: int,
    max_eigen: Optional[float] = None,
    l2_regularization: float = 0.0,
    min_constraint: Optional[float] = None,
    max_constraint: Optional[float] = None,
    x_init: Optional[torch.Tensor] = None,
    volume_mask: Optional[torch.Tensor] = None,
    projection_mask: Optional[torch.Tensor] = None,
    verbose: int = 1,
    callbacks: Optional[list[Callable]] = None,
) -> torch.Tensor:
    """Least-squares reconstructions of ``sino`` by Nesterov's accelerated
    gradient descent (Nesterov, 2003, section 2.2): batched (B, C, angles,
    detectors) or one (C, angles, detectors) sample, with ``num_iterations``
    iterations on

        min_x ||A x - y||^2 + l2_regularization ||x||^2.

    It is ts_algorithms' ``nag_ls``, in torch on the operator, so it works with
    any backend, on the sinogram's device.

    ``op``: the CT operator, or a Geometry to build it from. ``max_eigen``:
    the largest eigenvalue of A^T A, which sets the step size (estimated with
    ``ata_max_eigenvalue`` if None; for many reconstructions with one
    geometry, estimate it once). ``min_constraint``, ``max_constraint``:
    values clamped to at each iteration (None: not clamped). ``x_init``: the
    initial guess (zeros if None), one shared by all samples or one per
    sample. ``volume_mask``, ``projection_mask``: voxels and detector pixels
    that count (None: all). ``callbacks``: functions called as ``f(x,
    iteration)`` after every iteration; the iterations stop once one of them
    returns True.

    ``verbose``: 0, nothing shown; 1 (default), one progress bar (over the
    samples of a batch, or the iterations of one sample); 2, also the
    iterations of each sample of a batch.
    """
    callbacks = [] if callbacks is None else callbacks

    def recon_fn(op, sino_i, i):
        return _nag_ls_sample(
            op,
            sino_i,
            num_iterations,
            max_eigen,
            l2_regularization,
            min_constraint,
            max_constraint,
            per_sample(x_init, op, i),
            volume_mask,
            projection_mask,
            sample_verbose(sino, verbose) >= 1,
            callbacks,
        )

    return batched_reconstruction(recon_fn, sino, op, verbose, "NAG-LS")


@torch.no_grad()
def ata_max_eigenvalue(
    op,
    num_iterations: int = 50,
    stop_ratio: float = 1.01,
    volume_mask: Optional[torch.Tensor] = None,
    projection_mask: Optional[torch.Tensor] = None,
    device=None,
) -> float:
    """The largest eigenvalue of A^T A, from above: power iterations from an
    image of ones, with the lowest and highest ratios between successive
    iterates as bounds (Collatz-Wielandt; A^T A must be non-negative, as CT's
    is). Stops after ``num_iterations`` or once the bounds are within
    ``stop_ratio``; returns the upper bound (ts_algorithms'
    ``ATA_max_eigenvalue``)."""
    x = torch.ones(op.domain_shape, device=device)
    if volume_mask is not None:
        x = x * volume_mask
    upper = lower = torch.tensor(float("nan"))
    for _ in range(num_iterations):
        y = op(x)
        if projection_mask is not None:
            y = y * projection_mask
        x_next = op.adjoint(y)
        if volume_mask is not None:
            x_next = x_next * volume_mask
        ratio = x_next / x
        lower = torch.min(torch.nan_to_num(ratio, nan=float("inf")))
        upper = torch.max(torch.nan_to_num(ratio, nan=float("-inf")))
        x = x_next / ((upper + lower) / 2)
        if upper / lower <= stop_ratio:
            break
    return float(upper)


@torch.no_grad()
def _nag_ls_sample(
    op,
    y,
    num_iterations,
    max_eigen,
    l2_regularization,
    min_constraint,
    max_constraint,
    x_init,
    volume_mask,
    projection_mask,
    progress_bar,
    callbacks,
):
    device = y.device
    if max_eigen is None:
        max_eigen = ata_max_eigenvalue(
            op,
            volume_mask=volume_mask,
            projection_mask=projection_mask,
            device=device,
        )
    L = 2 * (max_eigen + l2_regularization)  # the gradient's Lipschitz constant
    if x_init is None:
        x = torch.zeros(op.domain_shape, device=device)
    else:
        x = x_init.detach().clone().to(device)
    z = x.clone()
    step_lambda = 0.0
    next_step_lambda = (1 + math.sqrt(1 + 4 * step_lambda**2)) / 2
    for iteration in trange(num_iterations, disable=not progress_bar):
        residual = op(z) - y
        if projection_mask is not None:
            residual = residual * projection_mask
        half_gradient = op.adjoint(residual) + l2_regularization * z
        if volume_mask is not None:
            half_gradient = half_gradient * volume_mask
        x_previous = x
        x = z - (2 / L) * half_gradient
        if min_constraint is not None or max_constraint is not None:
            x = x.clamp(min_constraint, max_constraint)
        # momentum
        step_lambda = next_step_lambda
        next_step_lambda = (1 + math.sqrt(1 + 4 * step_lambda**2)) / 2
        step_gamma = (1 - step_lambda) / next_step_lambda
        z = (1 - step_gamma) * x + step_gamma * x_previous
        if call_callbacks(callbacks, x, iteration):
            break
    return x
