# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""Import TIGRE only where CT functionality needs it.

TIGRE is LION's default CT backend, installed with LION (its prebuilt wheels,
on Linux and Windows x86-64). It runs on NVIDIA GPUs with CUDA, so it may be
missing or fail to load elsewhere: CT functions import it through
``import_tigre``, so that this gives a clear error at the point of use.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
from types import ModuleType

#: The TIGRE release LION installs and is tested with.
TIGRE_VERSION = "3.3.3"
#: The oldest TIGRE LION works with: its ``Ax``/``Atb`` keep PyTorch CUDA
#: tensors on their GPU (from 3.3.0), and its parallel-beam matched
#: backprojection is scaled like the cone-beam one (from 3.3.2).
TIGRE_OLDEST = "3.3.2"


def import_tigre(
    module: str = "tigre", feature: str = "This CT function"
) -> ModuleType:
    """The module ``module`` (``tigre`` or one of its submodules), imported, or
    an ImportError that says what is missing (or too old: before
    ``TIGRE_OLDEST``) and how to install it. ``feature``: what needs it, for
    the message (e.g. "CTProjectionOp")."""
    try:
        imported = importlib.import_module(module)
    except (ImportError, OSError) as error:  # its CUDA libraries can fail to load
        raise ImportError(
            f"{feature} needs `{module}`, part of the TIGRE CT backend, which is "
            f"not available: {error}. {_INSTALL}"
        ) from error
    installed = _installed_version()
    if installed is not None and _as_tuple(installed) < _as_tuple(TIGRE_OLDEST):
        raise ImportError(
            f"{feature} needs TIGRE {TIGRE_OLDEST} or later; {installed} is "
            f"installed. {_INSTALL}"
        )
    return imported


_INSTALL = (
    f"LION installs TIGRE {TIGRE_VERSION} on Linux (x86-64, ARM64) and Windows "
    "x86-64 (its prebuilt wheels, which need an NVIDIA driver). Elsewhere, "
    "build it (it needs the CUDA toolkit): pip install "
    f'"tigre @ git+https://github.com/CERN/TIGRE.git@v{TIGRE_VERSION}" '
    "(TIGRE isn't on PyPI: `pip install tigre` installs another package). Or "
    'use the tomosipo backend: CTProjectionOp(geometry, backend="tomosipo").'
)


@functools.lru_cache(maxsize=None)
def _installed_version() -> str | None:
    """TIGRE's installed version (its distribution's), or None if unknown.
    Read once: reading it costs about half a millisecond, and TIGRE is
    imported on every projection."""
    try:
        return importlib.metadata.version("tigre")
    except importlib.metadata.PackageNotFoundError:
        return None


def _as_tuple(version: str) -> tuple:
    """ "3.3.2" (or "3.3.2.dev1", "3.3.2+abc") as (3, 3, 2)."""
    numbers = []
    for part in version.replace("+", ".").split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        numbers.append(int(digits) if digits else 0)
    return tuple(numbers)
