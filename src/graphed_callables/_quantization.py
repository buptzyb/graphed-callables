"""Canonical public TE v2.16 quantization controls.

The standalone API intentionally omits TE's already-deprecated ``fp8_*``
aliases because this package has not shipped a compatibility obligation.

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
    """Apply released TE v2.16 defaults and per-module enable rules."""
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
    elif len(enabled) != num_callables:
        raise ValueError(
            f"enabled length ({len(enabled)}) must match callables length "
            f"({num_callables})"
        )

    return _QuantizationOptions(
        requested=requested,
        enabled=enabled,
        calibrating=calibrating,
        recipe=recipe,
        amax_reduction_group=amax_reduction_group,
        cache_quantized_params=cache_quantized_params,
    )
