# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""The TIGRE backend of ``CTProjectionOp`` (LION's default): LION's geometry
as TIGRE's, and its projection and backprojection in LION's layout through
TIGRE's PyTorch bindings (``tigre.utilities.pytorch_bindings``): ``Ax`` and
``Atb``, and ``to_autograd`` for their autograd functions.

LION's geometry is TIGRE's: the same angles, positions and directions, so
nothing is converted but the layout. An image is ``(z, y, x)`` in both; a
sinogram is ``(v, angles, u)`` in LION and ``(angles, v, u)`` in TIGRE (for 2D
sinograms, one detector row, the transpose between them is a view of the same
memory: no copy).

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
    TIGRE's parallel beam. TIGRE's parallel rays start at ``DSO`` from the
    centre and end on a detector at ``DSD - DSO`` on the other side, so these
    are outside the image (``parallel_distances``), whatever the geometry's
    ``dso`` and ``dsd``: a parallel beam's projections don't depend on them."""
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
        geo.DSO, geo.DSD = parallel_distances(geometry)
    geo.offOrigin = np.array(geometry.image_pos, dtype=float)
    geo.offDetector = np.array([0.0, 0.0])
    geo.rotDetector = np.array([0.0, 0.0, 0.0])
    geo.COR = 0.0
    geo.accuracy = 0.5
    geo.angles = np.asarray(geometry.angles, dtype=float)
    return geo, geo.angles


def parallel_distances(geometry) -> tuple[float, float]:
    """TIGRE's source-to-centre and source-to-detector distances (mm) for a
    parallel beam: twice and four times the radius of the circle, around the
    rotation axis, that holds the whole image, so the rays start and end
    outside it."""
    half_size = np.asarray(geometry.image_size, dtype=float)[1:] / 2
    offset = np.asarray(geometry.image_pos, dtype=float)[1:]
    radius = float(np.linalg.norm(half_size) + np.linalg.norm(offset))
    return 2 * radius, 4 * radius


def _bindings():
    return import_tigre("tigre.utilities.pytorch_bindings", "CTProjectionOp")


def _arguments(op):
    """TIGRE's arguments after the input: the geometry, the GPUs (None: all),
    and the volume's and sinogram's dimensions."""
    geo = op._tigre_geo
    volume = [int(n) for n in geo.nVoxel]
    sinogram = [len(geo.angles)] + [int(n) for n in geo.nDetector]
    return geo, None, volume, sinogram


def _image(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).contiguous()


def _tigre_sinogram(y: torch.Tensor) -> torch.Tensor:
    """LION's ``(..., v, angles, u)`` as TIGRE's ``(..., angles, v, u)``."""
    return y.to(torch.float32).transpose(-3, -2).contiguous()


def Ax(op, x: torch.Tensor) -> torch.Tensor:
    """The projections, ``(..., v, angles, u)``, of the image(s) ``x``,
    ``(..., z, y, x)``: TIGRE's ``Ax``, without autograd."""
    sino = _bindings().AXFunction.forward(_image(x), *_arguments(op), "matched")
    return sino.transpose(-3, -2)


def Atb(op, y: torch.Tensor, backprojection_type: str = "matched") -> torch.Tensor:
    """The backprojection, ``(..., z, y, x)``, of the projections ``y``,
    ``(..., v, angles, u)``: TIGRE's ``Atb``, without autograd.
    ``backprojection_type``: TIGRE's weights, "matched" (the operator's
    adjoint) or "FDK" (FDK's, and TIGRE's FBP's)."""
    bindings = _bindings()
    return bindings.ATBFunction.forward(
        _tigre_sinogram(y), *_arguments(op), backprojection_type
    )


def to_autograd(op, backprojection_type: str = "matched"):
    """``op``'s projection and backprojection as autograd functions, ``(A,
    AT)``, as tomosipo's ``to_autograd``: TIGRE's ``AXFunction`` and
    ``ATBFunction``, whose gradients are each other."""
    bindings = _bindings()

    def A(x):
        sino = bindings.AXFunction.apply(_image(x), *_arguments(op), "matched")
        return sino.transpose(-3, -2)

    def AT(y):
        return bindings.ATBFunction.apply(
            _tigre_sinogram(y), *_arguments(op), backprojection_type
        )

    return A, AT
