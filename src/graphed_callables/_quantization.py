"""Canonical TransformerEngine 2.19 quantization controls.

The standalone API intentionally omits TransformerEngine's deprecated
``fp8_*`` aliases because this package has no released compatibility
obligation for those names.

SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
"""

from __future__ import annotations

import typing


class _QuantizationOptions(typing.NamedTuple):
    """Normalized quantization controls consumed by the public wrapper."""

    requested: bool
    enabled: tuple[bool, ...]
    calibrating: bool
    recipe: object | None
    amax_reduction_group: object | None
    cache_quantized_params: bool


def _canonicalize_quantization_options(
    num_callables: int,
    *,
    enabled: bool | tuple[bool, ...] | None = None,
    calibrating: bool | None = None,
    recipe: object | None = None,
    amax_reduction_group: object | None = None,
    cache_quantized_params: bool | None = None,
) -> _QuantizationOptions:
    """Apply TE 2.19 defaults and per-module enable rules without importing TE."""
    requested = any(
        option is not None
        for option in (
            enabled,
            calibrating,
            recipe,
            amax_reduction_group,
            cache_quantized_params,
        )
    )

    if enabled is None:
        enabled = False
    if calibrating is None:
        calibrating = False
    if cache_quantized_params is None:
        cache_quantized_params = False

    if not isinstance(enabled, tuple):
        if not isinstance(enabled, bool):
            raise TypeError(
                "enabled must be a bool or a tuple of bools, but got "
                f"{type(enabled).__name__}"
            )
        enabled = (enabled,) * num_callables
    elif not all(isinstance(value, bool) for value in enabled):
        raise TypeError("enabled tuple entries must all be bools")
    elif len(enabled) != num_callables:
        raise ValueError(
            f"enabled length ({len(enabled)}) must match callables length "
            f"({num_callables})"
        )

    if not isinstance(calibrating, bool):
        raise TypeError(
            f"calibrating must be a bool, but got {type(calibrating).__name__}"
        )
    if not isinstance(cache_quantized_params, bool):
        raise TypeError(
            "cache_quantized_params must be a bool, but got "
            f"{type(cache_quantized_params).__name__}"
        )

    return _QuantizationOptions(
        requested=requested,
        enabled=enabled,
        calibrating=calibrating,
        recipe=recipe,
        amax_reduction_group=amax_reduction_group,
        cache_quantized_params=cache_quantized_params,
    )


__all__ = ["_QuantizationOptions", "_canonicalize_quantization_options"]
