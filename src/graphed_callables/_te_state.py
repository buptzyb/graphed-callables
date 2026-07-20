"""TransformerEngine CUDA-graph state helpers.

Derived from TransformerEngine ``869f99c`` graph, distributed, module,
and operation state contracts; see PROVENANCE.md for the exact mapping.
This module extracts generator-valued tracker entries and manages TE/FP8
module state. Generic RNG validation, identity deduplication, state lifetime,
and graph registration remain in the pure-torch ``_rng.py``.

SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
"""

from __future__ import annotations

import typing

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


class _FP8ModuleState(typing.NamedTuple):
    """Capture-time tensor and metadata snapshot for one module-tree entry."""

    kind: str | None
    tensors: object | None
    metadata: object | None


def save_fp8_tensors(
    modules: tuple[torch.nn.Module, ...],
    recipe: object | None,
    te_graph_runtime: object | None,
) -> list[_FP8ModuleState] | None:
    """Save TE ``869f99c`` DelayedScaling tensors before capture."""
    if te_graph_runtime is None or not isinstance(
        recipe, te_graph_runtime.DelayedScaling
    ):
        return None

    fp8_tensors: list[_FP8ModuleState] = []
    for module in modules:
        for child in module.modules():
            if isinstance(child, te_graph_runtime.TransformerEngineBaseModule):
                metadata = {
                    key: (key in child.fp8_meta, child.fp8_meta.get(key))
                    for key in ("recipe", "fp8_group")
                }
                module_tensors = child.get_fp8_meta_tensors()
                if child.primary_weights_in_fp8:
                    child.adjust_amax_history_length(recipe.amax_history_len)
                fp8_tensors.append(
                    _FP8ModuleState("base", module_tensors, metadata)
                )
            elif isinstance(child, te_graph_runtime.BasicOperation):
                metadata = None
                module_tensors = child._save_fp8_metas()
                if child._fp8_metas is not None:
                    metadata = {
                        mode: None
                        if fp8_meta is None
                        else {
                            key: (key in fp8_meta, fp8_meta.get(key))
                            for key in ("recipe", "fp8_group")
                        }
                        for mode, fp8_meta in child._fp8_metas.items()
                    }
                child.reset_recipe_state(recipe=recipe)
                if module_tensors is None:
                    # Match the released helper for lazily initialized ops:
                    # retain the capture-created state needed by replay.
                    module_tensors = child._save_fp8_metas()
                fp8_tensors.append(
                    _FP8ModuleState("basic", module_tensors, metadata)
                )
            else:
                fp8_tensors.append(_FP8ModuleState(None, None, None))
    return fp8_tensors


def restore_fp8_tensors(
    modules: tuple[torch.nn.Module, ...],
    fp8_tensors: list[_FP8ModuleState] | None,
    te_graph_runtime: object | None,
) -> None:
    """Restore saved TE tensors with an explicit module-tree size check."""
    if fp8_tensors is None:
        return
    if te_graph_runtime is None:
        raise AssertionError("Saved TE state requires the TE graph runtime.")

    module_tree = [child for module in modules for child in module.modules()]
    if len(module_tree) != len(fp8_tensors):
        raise RuntimeError(
            "Saved TE/FP8 state has "
            f"{len(fp8_tensors)} module entries, but the restore tree has "
            f"{len(module_tree)}. The module tree changed during capture."
        )
    for child, module_state in zip(module_tree, fp8_tensors):
        if module_state.kind == "base":
            if not isinstance(child, te_graph_runtime.TransformerEngineBaseModule):
                raise RuntimeError(
                    "Saved TE base-module state no longer matches the module tree."
                )
            module_tensors = module_state.tensors
            if module_tensors is not None:
                history_lengths = {
                    tensors[1].shape[0] for tensors in module_tensors.values()
                }
                if len(history_lengths) != 1:
                    raise RuntimeError(
                        "Saved TE forward/backward amax histories have different lengths."
                    )
                child.adjust_amax_history_length(history_lengths.pop())
            child.reset_fp8_meta_tensors(module_tensors)
            for key, (present, value) in module_state.metadata.items():
                if present:
                    child.fp8_meta[key] = value
                else:
                    child.fp8_meta.pop(key, None)
        elif module_state.kind == "basic":
            if not isinstance(child, te_graph_runtime.BasicOperation):
                raise RuntimeError(
                    "Saved TE BasicOperation state no longer matches the module tree."
                )
            if module_state.metadata is None:
                # A zero-quantizer op such as Bias can remain uninitialized
                # after capture even though reset_recipe_state temporarily
                # produced an empty saved mapping. There are no static FP8
                # tensors to retain in that case.
                if child._fp8_metas is None:
                    if any(
                        child.num_quantizers(mode)
                        for mode in ("forward", "backward")
                    ):
                        raise RuntimeError(
                            "A captured TE BasicOperation with quantizers lost its "
                            "FP8 metadata during capture."
                        )
                    continue
                child._load_fp8_metas(module_state.tensors)
                continue
            active_metadata = [
                metadata
                for metadata in module_state.metadata.values()
                if metadata is not None
            ]
            if not active_metadata:
                # Preserve the exact initialized container shape for a
                # zero-quantizer op whose forward/backward modes were None.
                child._fp8_metas = {
                    mode: None for mode in module_state.metadata
                }
                continue
            recipes = [
                metadata["recipe"][1]
                for metadata in active_metadata
                if metadata["recipe"][0]
            ]
            child.reset_recipe_state(recipe=recipes[0] if recipes else None)
            if child._fp8_metas is None:
                raise RuntimeError(
                    "A captured TE BasicOperation could not restore its FP8 "
                    "metadata container."
                )
            child._load_fp8_metas(module_state.tensors)
            for mode, metadata in module_state.metadata.items():
                if metadata is None:
                    child._fp8_metas[mode] = None
                    continue
                if child._fp8_metas[mode] is None:
                    raise RuntimeError(
                        f"A captured TE BasicOperation could not restore {mode} "
                        "FP8 metadata."
                    )
                for key, (present, value) in metadata.items():
                    if present:
                        child._fp8_metas[mode][key] = value
                    else:
                        child._fp8_metas[mode].pop(key, None)
        elif module_state.kind is not None:
            raise RuntimeError(f"Unknown saved TE module-state kind {module_state.kind!r}.")


def _te_state_modules(
    module: torch.nn.Module,
    te_graph_runtime: object | None,
) -> tuple[torch.nn.Module, ...]:
    """Expand one forward-hook target to TE ``869f99c`` stateful modules."""
    if te_graph_runtime is None:
        return ()
    if isinstance(
        module,
        (
            te_graph_runtime.TransformerEngineBaseModule,
            te_graph_runtime.BasicOperation,
        ),
    ):
        return (module,)
    if not isinstance(module, te_graph_runtime.Sequential):
        return ()
    if module._module_groups is None:
        raise RuntimeError(
            "TE Sequential module groups must be initialized by warmup."
        )
    modules: list[torch.nn.Module] = []
    for module_group in module._module_groups:
        if isinstance(module_group, te_graph_runtime.OperationFuser):
            modules.extend(module_group._basic_ops)
    return tuple(modules)


def _prepare_te_state_for_replay(
    modules: set[torch.nn.Module],
    te_graph_runtime: object | None,
) -> None:
    """Attach active recipe/group metadata and global amax buffers at replay."""
    if te_graph_runtime is None:
        return
    manager = te_graph_runtime.FP8GlobalStateManager
    if not manager.is_fp8_enabled():
        return

    recipe = manager.get_fp8_recipe()
    group = manager.get_fp8_group()
    for module in modules:
        if isinstance(module, te_graph_runtime.TransformerEngineBaseModule):
            if (
                type(module).__name__ == "DotProductAttention"
                and not getattr(recipe, "fp8_mha", False)
                and not getattr(recipe, "fp8_dpa", False)
            ):
                continue
            module.fp8_meta["fp8_group"] = group
            module.fp8_meta["recipe"] = recipe
            manager.add_fp8_tensors_to_global_buffer(module.fp8_meta)
        elif isinstance(module, te_graph_runtime.BasicOperation):
            if module._fp8_metas is None:
                raise RuntimeError(
                    "A captured TE BasicOperation has no initialized FP8 metadata."
                )
            for mode in ("forward", "backward"):
                if not module.num_quantizers(mode):
                    continue
                fp8_meta = module._fp8_metas[mode]
                if fp8_meta is None:
                    raise RuntimeError(
                        f"A captured TE BasicOperation has no {mode} FP8 metadata."
                    )
                fp8_meta["fp8_group"] = group
                fp8_meta["recipe"] = recipe
                manager.add_fp8_tensors_to_global_buffer(fp8_meta)


__all__ = [
    "_FP8ModuleState",
    "_get_te_tracker_generators",
    "_prepare_te_state_for_replay",
    "_te_state_modules",
    "restore_fp8_tensors",
    "save_fp8_tensors",
]
