"""TransformerEngine CUDA-graph state helpers.

This module extracts generator-valued entries from the graph-safe RNG tracker
published by TransformerEngine ``869f99c``. Generic validation, identity
deduplication, state lifetime, and graph registration remain in ``_rng.py``.

SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
"""

from __future__ import annotations

import torch

from ._rng import _deduplicate_generators


def _get_te_tracker_generators(
    rng_runtime: object | None,
) -> tuple[torch.Generator, ...]:
    """Return active TE graph-safe generators without scanning Python objects.

    Older tracker implementations may publish tensor-form states. Those are
    deliberately ignored because ``CUDAGraph.register_generator_state`` only
    accepts ``torch.Generator`` objects.
    """
    if rng_runtime is None:
        return ()
    graph_safe_rng_available = getattr(
        rng_runtime, "graph_safe_rng_available", None
    )
    get_all_rng_states = getattr(rng_runtime, "get_all_rng_states", None)
    if not callable(graph_safe_rng_available) or not callable(get_all_rng_states):
        return ()
    if not graph_safe_rng_available():
        return ()
    states = get_all_rng_states()
    values = getattr(states, "values", None)
    if not callable(values):
        return ()
    return _deduplicate_generators(
        tuple(state for state in values() if isinstance(state, torch.Generator))
    )


__all__ = ["_get_te_tracker_generators"]
