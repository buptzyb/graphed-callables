"""Lazy TransformerEngine boundary for the optional ``[te]`` stack.

Importing :mod:`graphed_callables` never imports this module. TE-only layers
call :func:`require_te` when their behavior is requested, so a base install
retains every pure-PyTorch feature without TransformerEngine present.

SPDX-License-Identifier: BSD-3-Clause
"""

from __future__ import annotations

import importlib
import re
import sys
from importlib import metadata
from types import ModuleType


_SUPPORTED_MAJOR_MINOR = (2, 19)
_TE_CHECKED = False
_TE_MODULE: ModuleType | None = None
_TE_VERSION: str | None = None
_TE_ERROR: Exception | None = None


def _major_minor(version: str) -> tuple[int, int]:
    """Parse the numeric release prefix without adding a runtime dependency."""
    match = re.match(r"^(\d+)\.(\d+)(?:\D.*)?$", version)
    if match is None:
        raise RuntimeError(
            f"Cannot parse installed TransformerEngine version {version!r}."
        )
    return int(match.group(1)), int(match.group(2))


def _load_optional_te() -> ModuleType | None:
    """Load the compatible PyTorch extension once and retain the failure."""
    global _TE_CHECKED, _TE_ERROR, _TE_MODULE, _TE_VERSION
    if _TE_CHECKED:
        return _TE_MODULE

    _TE_CHECKED = True
    try:
        _TE_VERSION = metadata.version("transformer-engine")
        if _major_minor(_TE_VERSION) != _SUPPORTED_MAJOR_MINOR:
            raise RuntimeError(
                "graphed-callables requires TransformerEngine 2.19.x for TE "
                f"features, but found {_TE_VERSION}."
            )
        _TE_MODULE = importlib.import_module("transformer_engine.pytorch")
    except Exception as error:  # exact loader failure is environment-specific
        _TE_ERROR = error
        _TE_MODULE = None
    return _TE_MODULE


def te_available() -> bool:
    """Return whether a compatible TransformerEngine PyTorch runtime loaded."""
    return _load_optional_te() is not None


def compatible_te_is_loaded() -> bool:
    """Return whether the application has already loaded compatible TE."""
    if "transformer_engine.pytorch" not in sys.modules:
        return False
    try:
        return (
            _major_minor(metadata.version("transformer-engine"))
            == _SUPPORTED_MAJOR_MINOR
        )
    except Exception:  # an unrelated or broken TE must not affect base calls
        return False


def te_required_error(feature: str) -> RuntimeError:
    """Build an actionable error for a requested TE-only feature."""
    _load_optional_te()
    version_detail = (
        f" Installed version: {_TE_VERSION}." if _TE_VERSION is not None else ""
    )
    failure_detail = f" Loader error: {_TE_ERROR}" if _TE_ERROR is not None else ""
    return RuntimeError(
        f"{feature} requires TransformerEngine PyTorch 2.19.x. Install "
        f"graphed-callables[te].{version_detail}{failure_detail}"
    )


def require_te(feature: str) -> ModuleType:
    """Return the compatible TE PyTorch module or fail at the feature boundary."""
    module = _load_optional_te()
    if module is None:
        raise te_required_error(feature) from _TE_ERROR
    return module


def require_te_quantization(feature: str) -> ModuleType:
    """Return TE 2.19's quantization runtime lazily."""
    module = require_te(feature)
    try:
        return importlib.import_module(f"{module.__name__}.quantization")
    except Exception as error:  # exact loader failure is environment-specific
        raise RuntimeError(
            f"{feature} requires TransformerEngine PyTorch 2.19.x "
            f"quantization support. Loader error: {error}"
        ) from error


def require_te_rng(feature: str) -> ModuleType:
    """Return TE 2.19's graph-safe RNG tracker runtime lazily."""
    module = require_te(feature)
    try:
        return importlib.import_module(f"{module.__name__}.distributed")
    except Exception as error:  # exact loader failure is environment-specific
        raise RuntimeError(
            f"{feature} requires TransformerEngine PyTorch 2.19.x "
            f"graph-safe RNG support. Loader error: {error}"
        ) from error


def require_te_graph(feature: str) -> ModuleType:
    """Return TE 2.19's CUDA graph runtime lazily."""
    module = require_te(feature)
    try:
        return importlib.import_module(f"{module.__name__}.graph")
    except Exception as error:  # exact loader failure is environment-specific
        raise RuntimeError(
            f"{feature} requires TransformerEngine PyTorch 2.19.x "
            f"CUDA graph support. Loader error: {error}"
        ) from error


__all__ = [
    "compatible_te_is_loaded",
    "require_te",
    "require_te_graph",
    "require_te_quantization",
    "require_te_rng",
    "te_available",
    "te_required_error",
]
