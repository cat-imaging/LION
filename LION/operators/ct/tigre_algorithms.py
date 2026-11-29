# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""TIGRE's reconstruction algorithms (``tigre.algorithms``) on LION's data:
``tigre_algorithm("ossart", sino, op, niter=50)``."""

from __future__ import annotations

import copy

import numpy as np
import torch

from LION.operators.ct import _tigre
from LION.operators.ct._batching import batched_reconstruction
from LION.operators.ct.CTProjectionOp import CTProjectionOp
from LION.operators.ct.ct_geometry import Geometry
from LION.utils.tigre_import import import_tigre


def tigre_algorithm(
    name: str, sino: torch.Tensor, op: CTProjectionOp | Geometry, **kwargs
) -> torch.Tensor:
    """TIGRE's algorithm ``name`` (any of ``tigre.algorithms``: "fdk",
    "ossart", "cgls", "fista", "os_asd_pocs", ...) on the sinogram(s)
    ``sino``, ``(B, 1, angles, detectors)`` or one ``(1, angles, detectors)``,
    for the geometry of ``op`` (a CT operator, whatever its backend, or a
    ``Geometry``). ``kwargs`` go to the algorithm (e.g. ``niter``, ``lmbda``,
    ``gpuids``; see TIGRE's documentation).

    The images, ``(B, 1, H, W)`` or ``(1, H, W)``, are on ``sino``'s device.
    TIGRE's algorithms run on NumPy arrays (through the CPU), sample by sample,
    and aren't differentiable. They use TIGRE's own projectors and scaling;
    for an algorithm that returns several values, the image is the first."""
    tigre = import_tigre("tigre", "tigre_algorithm")
    algorithm = getattr(tigre.algorithms, name, None)
    if not callable(algorithm):
        available = sorted(
            n
            for n in dir(tigre.algorithms)
            if not n.startswith("_") and callable(getattr(tigre.algorithms, n))
        )
        raise ValueError(
            f"tigre.algorithms has no algorithm {name!r}; it has {available}"
        )
    geometry = op if isinstance(op, Geometry) else op.geometry
    tigre_op = CTProjectionOp(copy.deepcopy(geometry), backend="tigre")

    def recon_fn(op, sino_i, i):
        if _tigre.FLIP_U:
            sino_i = sino_i.flip(-1)
        proj = sino_i.permute(1, 0, 2).detach().to(torch.float32).cpu().numpy()
        image = algorithm(
            np.ascontiguousarray(proj), op._tigre_geo, op._tigre_angles, **kwargs
        )
        if isinstance(image, tuple):
            image = image[0]
        return torch.as_tensor(np.asarray(image), device=sino_i.device)

    with torch.no_grad():
        return batched_reconstruction(recon_fn, sino, tigre_op)
