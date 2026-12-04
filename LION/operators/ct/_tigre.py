# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""The TIGRE backend of ``CTProjectionOp``: LION's geometry as TIGRE's, its
projection and backprojection in LION's layout through TIGRE's PyTorch
bindings (``tigre.utilities.pytorch_bindings``, with their gradients), and the
filtering of FDK.

LION's geometry is TIGRE's: the same angles, positions and directions, so
nothing is converted but the layout. An image is ``(z, y, x)`` in both; a
sinogram is ``(v, angles, u)`` in LION and ``(angles, v, u)`` in TIGRE (for 2D
sinograms, one detector row, the two hold the same memory: no copy).

CUDA tensors stay on their GPU; tensors on the CPU go through NumPy, on all
GPUs. Needs TIGRE >= 3.3.2 (its parallel-beam matched backprojection is
scaled like the cone-beam one).
"""

from __future__ import annotations

import numpy as np
import torch

from LION.utils.tigre_import import import_tigre


def tigre_geometry(geometry):
    """TIGRE's geometry and angles (radians) for a LION CT ``Geometry``.

    Fan beam is TIGRE's cone beam with one detector row; parallel beam is
    TIGRE's parallel beam (whose source distances only scale FBP's filter and
    are set equal)."""
    tigre_geometry_module = import_tigre("tigre.utilities.geometry", "CTProjectionOp")
    geo = tigre_geometry_module.Geometry()
    fan = geometry.mode == "fan"
    geo.mode = "cone" if fan else "parallel"
    geo.nVoxel = np.array(geometry.image_shape, dtype=np.int64)
    geo.sVoxel = np.array(geometry.image_size, dtype=float)
    geo.dVoxel = geo.sVoxel / geo.nVoxel
    geo.nDetector = np.array(geometry.detector_shape, dtype=np.int64)
    geo.sDetector = np.array(geometry.detector_size, dtype=float)
    geo.dDetector = geo.sDetector / geo.nDetector
    if fan:
        geo.DSO = float(geometry.dso)
        geo.DSD = float(geometry.dsd)
    else:
        geo.DSO = geo.DSD = 1.0
    geo.offOrigin = np.array(geometry.image_pos, dtype=float)
    geo.offDetector = np.array([0.0, 0.0])
    geo.rotDetector = np.array([0.0, 0.0, 0.0])
    geo.COR = 0.0
    geo.accuracy = 0.5
    geo.angles = np.asarray(geometry.angles, dtype=float)
    return geo, geo.angles


def _bindings():
    return import_tigre("tigre.utilities.pytorch_bindings", "CTProjectionOp")


def _dimensions(op):
    geo = op._tigre_geo
    volume = [int(n) for n in geo.nVoxel]
    sinogram = [len(geo.angles)] + [int(n) for n in geo.nDetector]
    return volume, sinogram


def project(op, x: torch.Tensor) -> torch.Tensor:
    """The projections, ``(..., v, angles, u)``, of the image(s) ``x``,
    ``(..., z, y, x)``: TIGRE's ``AXFunction``, whose gradient is the matched
    backprojection."""
    volume, sinogram = _dimensions(op)
    sino = _bindings().AXFunction.apply(
        x.to(torch.float32).contiguous(),
        op._tigre_geo,
        None,
        volume,
        sinogram,
        "matched",
    )
    return sino.transpose(-3, -2)  # (angles, v, u) -> (v, angles, u)


def backproject(op, y: torch.Tensor, backprojection_type: str = "matched"):
    """The backprojection, ``(..., z, y, x)``, of the projections ``y``,
    ``(..., v, angles, u)``: TIGRE's ``ATBFunction``, whose gradient is the
    projection. ``backprojection_type``: TIGRE's weights, "matched" (the
    operator's adjoint) or "FDK" (FDK's, and TIGRE's FBP's)."""
    volume, sinogram = _dimensions(op)
    sino = y.to(torch.float32).transpose(-3, -2).contiguous()
    return _bindings().ATBFunction.apply(
        sino, op._tigre_geo, None, volume, sinogram, backprojection_type
    )


def _next_pow2_exponent(n: int) -> int:
    i = 1
    while 2**i <= n:
        i += 1
    return i


def ramp_filter(n_detectors: int) -> np.ndarray:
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


def filter_projections(y: torch.Tensor, n_angles: int, scale: float) -> torch.Tensor:
    """The rows of ``y`` (detector columns last) filtered with TIGRE's
    Ram-Lak filter (zero-padded), times ``scale * (2 pi / n_angles)``."""
    n_u = y.shape[-1]
    filt = torch.from_numpy(ramp_filter(n_u)).to(y.device)
    length = filt.shape[0]
    padding = (length - n_u) // 2
    padded = torch.nn.functional.pad(y, (padding, length - n_u - padding))
    filtered = torch.fft.ifft(torch.fft.fft(padded, dim=-1) * filt, dim=-1).real
    return filtered[..., padding : padding + n_u] * (scale * 2 * np.pi / n_angles)


def fdk_sample(op, y: torch.Tensor, differentiable: bool) -> torch.Tensor:
    """TIGRE's FDK (fan beam) or FBP (parallel beam) of one ``(v, angles, u)``
    sinogram, as ``tigre.algorithms.fdk`` / ``fbp`` without Parker weights:
    cosine weights (fan beam), TIGRE's Ram-Lak filter, then the
    backprojection with FDK's weights. In torch, on the sinogram's device;
    ``differentiable``: with gradients (TIGRE's ``ATBFunction``)."""
    geometry = op.geometry
    n_v, n_angles, n_u = y.shape
    dv, du = np.asarray(geometry.pixel_size, dtype=float)
    fan = geometry.mode == "fan"
    if fan:
        dsd, dso = float(geometry.dsd), float(geometry.dso)
        u = (torch.arange(n_u, device=y.device) - n_u / 2 + 0.5) * du
        v = (torch.arange(n_v, device=y.device) - n_v / 2 + 0.5) * dv
        weight = dsd / torch.sqrt(dsd**2 + v[:, None] ** 2 + u[None, :] ** 2)
        y = y * weight[:, None, :].to(y.dtype)
        scale = (dsd / dso) / (4 * du)
    else:
        scale = 1 / (4 * du)
    y = filter_projections(y, n_angles, scale).to(torch.float32)
    if differentiable:
        return backproject(op, y, "FDK")
    with torch.no_grad():
        return backproject(op, y, "FDK")
