"""TransformerEngine CUDA-graph state helpers.

Derived from the released TransformerEngine v2.16 graph, distributed, module,
and operation state contracts; see PROVENANCE.md for the exact mapping.
This module imports torch only and receives the optional TE runtime as an
opaque object, preserving the lazy dependency boundary.

SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
"""

from __future__ import annotations

import torch


def _register_extra_generator_states(
    fwd_graphs: list[torch.cuda.CUDAGraph],
    bwd_graphs: list[torch.cuda.CUDAGraph],
    bwd_dw_graphs: list[torch.cuda.CUDAGraph],
    generator_states: tuple[torch.Generator, ...],
) -> None:
    """Register every named graph-safe generator with every graph kind."""
    if not (len(fwd_graphs) == len(bwd_graphs) == len(bwd_dw_graphs)):
        raise AssertionError("CUDA graph groups must have matching lengths.")
    for state in generator_states:
        for fwd_graph, bwd_graph, bwd_dw_graph in zip(
            fwd_graphs, bwd_graphs, bwd_dw_graphs
        ):
            fwd_graph.register_generator_state(state)
            bwd_graph.register_generator_state(state)
            bwd_dw_graph.register_generator_state(state)
