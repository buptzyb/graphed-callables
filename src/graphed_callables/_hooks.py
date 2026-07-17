"""Capture-time hook type and container validation.

Derived from TransformerEngine PR #2831 at
9ad510399a71b2273a35f1caba9393ff771fcc82.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

_CaptureTimeHooks: TypeAlias = dict[str, dict[object, Callable[[object], None]]]

_CAPTURE_TIME_HOOK_KEYS = (
    "forward_pre_hooks",
    "forward_hooks",
    "backward_pre_hooks",
    "backward_hooks",
)


def _canonicalize_capture_time_hooks(
    num_callables: int,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None,
) -> list[_CaptureTimeHooks]:
    """Validate, copy, and fill all supported per-callable hook maps."""
    if capture_time_hooks is None:
        capture_time_hooks = [None] * num_callables
    if not isinstance(capture_time_hooks, list):
        raise TypeError("capture_time_hooks must be a list or None.")
    if len(capture_time_hooks) != num_callables:
        raise ValueError(
            f"capture_time_hooks has {len(capture_time_hooks)} entries, "
            f"but there are {num_callables} callables."
        )

    canonicalized: list[_CaptureTimeHooks] = []
    for callable_idx, hooks in enumerate(capture_time_hooks):
        if hooks is None:
            hooks = {}
        if not isinstance(hooks, dict):
            raise TypeError(
                "capture_time_hooks entries must be dicts or None, "
                f"but entry {callable_idx} has type {type(hooks).__name__}."
            )

        unexpected_keys = sorted(set(hooks) - set(_CAPTURE_TIME_HOOK_KEYS), key=repr)
        if unexpected_keys:
            raise ValueError(
                f"Unknown capture_time_hooks keys for callable {callable_idx}: "
                f"{unexpected_keys}. Supported keys are "
                f"{list(_CAPTURE_TIME_HOOK_KEYS)}."
            )

        callable_hooks: _CaptureTimeHooks = {}
        for hook_kind in _CAPTURE_TIME_HOOK_KEYS:
            hook_map = hooks.get(hook_kind, {})
            if not isinstance(hook_map, dict):
                raise TypeError(
                    f"capture_time_hooks[{callable_idx}][{hook_kind!r}] "
                    f"must be a dict, but got {type(hook_map).__name__}."
                )
            for hook_id, hook in hook_map.items():
                if not callable(hook):
                    raise TypeError(
                        f"capture_time_hooks[{callable_idx}][{hook_kind!r}]"
                        f"[{hook_id!r}] must be callable."
                    )
            callable_hooks[hook_kind] = dict(hook_map)
        canonicalized.append(callable_hooks)

    return canonicalized
