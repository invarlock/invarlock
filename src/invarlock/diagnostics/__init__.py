"""Optional numeric diagnostics for InvarLock.

NumPy loads on demand for array observations. Comparing retained losses
across four settings uses only the standard library.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .settings import paired_settings

if TYPE_CHECKING:
    from .moe_drop import moe_drop_observation
    from .observations import (
        DiagnosticInputError,
        canonical_observation_bytes,
        moe_routing_observation,
        overflow_observation,
        rmt_observation,
        rounding_observation,
        spectral_observation,
        variance_observation,
    )

__all__ = [
    "DiagnosticInputError",
    "canonical_observation_bytes",
    "moe_drop_observation",
    "moe_routing_observation",
    "overflow_observation",
    "paired_settings",
    "rmt_observation",
    "rounding_observation",
    "spectral_observation",
    "variance_observation",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    try:
        module = import_module(
            ".moe_drop" if name == "moe_drop_observation" else ".observations", __name__
        )
    except ModuleNotFoundError as exc:
        if exc.name == "numpy" or exc.name == "numpy.typing":
            raise ImportError(
                "diagnostics require NumPy; install the optional "
                "'invarlock[diagnostics]' extra"
            ) from exc
        raise
    return getattr(module, name)
