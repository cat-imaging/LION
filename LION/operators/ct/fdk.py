# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
from __future__ import annotations

import numpy as np
import torch

from LION.operators.ct import _tigre
from LION.operators.ct.ct_geometry import Geometry
from LION.operators.Operator import Operator


def fdk(
    sino: torch.Tensor,
    op: Operator | Geometry,
    clip: bool = True,
) -> torch.Tensor:
    """FDK (fan or cone beam) or FBP (parallel beam) reconstruction of
    ``sino``: batched (B, C, angles, detectors) or one (C, angles, detectors)
    sample, the result laid out the same way.

    ``op``: the CT operator, or a Geometry to build it from. ``clip``: set
    negative values to zero.

    Differentiable with respect to ``sino`` when ``sino`` needs gradients
    (``sino.requires_grad``, with gradients enabled), e.g. FDK of a network's
    output: the backprojection then goes through the backend's autograd
    function (as ``op.autograd()``), slightly slower and using more memory.
    Otherwise no autograd graph is built.

    TIGRE's FDK/FBP (``tigre.algorithms.fdk``/``fbp``, without Parker weights),
    in torch: cosine weights (fan beam), TIGRE's Ram-Lak filter, then TIGRE's
    backprojection with FDK's weights. With the tomosipo backend,
    ts_algorithms' ``fdk``/``fbp``."""

    if isinstance(op, Geometry):
        op = op.make_operator()
    batched = sino.dim() == 4
    # stacked (not written into a new tensor) to keep autograd graphs
    recon = torch.stack([_fdk_sample(op, y) for y in (sino if batched else sino[None])])
    if clip:
        recon = torch.clip(recon, min=0)
    return recon if batched else recon[0]


def _fdk_sample(op, y: torch.Tensor) -> torch.Tensor:
    """FDK (fan beam) or FBP (parallel beam) of one ``(v, angles, u)``
    sinogram, on its device."""
    if op.backend == "tomosipo":
        from LION.operators.ct import _tomosipo

        return _tomosipo.fdk_sample(op, y)

    geometry = op.geometry
    n_v, n_angles, n_u = y.shape
    dv, du = np.asarray(geometry.pixel_size, dtype=float)
    if geometry.mode == "fan":
        dsd, dso = float(geometry.dsd), float(geometry.dso)
        u = (torch.arange(n_u, device=y.device) - n_u / 2 + 0.5) * du
        v = (torch.arange(n_v, device=y.device) - n_v / 2 + 0.5) * dv
        weight = dsd / torch.sqrt(dsd**2 + v[:, None] ** 2 + u[None, :] ** 2)
        y = y * weight[:, None, :].to(y.dtype)
        scale = (dsd / dso) / (4 * du)
    else:
        scale = 1 / (4 * du)
    y = _filter_projections(y, n_angles, scale).to(torch.float32)
    if torch.is_grad_enabled() and y.requires_grad:
        return _tigre.to_autograd(op, "FDK")[1](y)
    return _tigre.Atb(op, y, "FDK")


def _next_pow2_exponent(n: int) -> int:
    i = 1
    while 2**i <= n:
        i += 1
    return i


def _ramp_filter(n_detectors: int) -> np.ndarray:
    """TIGRE's Ram-Lak filter in Fourier space (``tigre.utilities.filtering``),
    for rows of ``n_detectors`` padded to its length."""
    length = max(64, 2 ** _next_pow2_exponent(2 * n_detectors))
    nn = np.arange(-length / 2, length / 2)
    kernel = np.zeros(nn.shape, dtype=np.float32)
    kernel[int(length / 2)] = 1 / 4
    odd = nn % 2 == 1
    kernel[odd] = -1 / (np.pi * nn[odd]) ** 2
    filt = (np.abs(np.fft.fft(kernel)) * 2)[: length // 2 + 1]
    filt = np.hstack((filt, filt[1:-1][::-1]))
    return filt.astype(np.float32)


def _filter_projections(y: torch.Tensor, n_angles: int, scale: float) -> torch.Tensor:
    """The rows of ``y`` (detector columns last) filtered with TIGRE's
    Ram-Lak filter (zero-padded), times ``scale * (2 pi / n_angles)``."""
    n_u = y.shape[-1]
    filt = torch.from_numpy(_ramp_filter(n_u)).to(y.device)
    length = filt.shape[0]
    padding = (length - n_u) // 2
    padded = torch.nn.functional.pad(y, (padding, length - n_u - padding))
    filtered = torch.fft.ifft(torch.fft.fft(padded, dim=-1) * filt, dim=-1).real
    return filtered[..., padding : padding + n_u] * (scale * 2 * np.pi / n_angles)
