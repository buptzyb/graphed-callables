"""Capture-time hook container validation.

Derived from TransformerEngine PR #2831 and the v2.16 warmup-hook contract;
see PROVENANCE.md for pinned commits and the simplified public contract.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias


_CaptureTimeHooks: TypeAlias = dict[
    str, dict[object, Callable[[object], None]]
]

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
    """Validate and copy the simplified TE PR #2831 hook containers."""
    if capture_time_hooks is None:
        return [{} for _ in range(num_callables)]
    if not isinstance(capture_time_hooks, list):
        raise TypeError("capture_time_hooks must be a list or None.")
    if len(capture_time_hooks) != num_callables:
        raise ValueError(
            f"capture_time_hooks has {len(capture_time_hooks)} entries but there are "
            f"{num_callables} callables"
        )

    canonicalized: list[_CaptureTimeHooks] = []
    for callable_idx, hooks in enumerate(capture_time_hooks):
        if hooks is None:
            canonicalized.append({})
            continue
        if not isinstance(hooks, dict):
            raise TypeError(
                "capture_time_hooks entries must be dicts or None, "
                f"but entry {callable_idx} has type {type(hooks).__name__}."
            )
        unknown_keys = sorted(
            set(hooks) - set(_CAPTURE_TIME_HOOK_KEYS), key=repr
        )
        if unknown_keys:
            raise ValueError(
                f"Unknown capture_time_hooks keys for callable {callable_idx}: "
                f"{unknown_keys}. Supported keys are {list(_CAPTURE_TIME_HOOK_KEYS)}."
            )

        callable_hooks: _CaptureTimeHooks = {}
        for hook_kind, hook_map in hooks.items():
            if not isinstance(hook_map, dict):
                raise TypeError(
                    f"capture_time_hooks[{callable_idx}][{hook_kind!r}] must be a dict, "
                    f"but got {type(hook_map).__name__}."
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
