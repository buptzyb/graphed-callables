# Derived from PyTorch v2.11.0 torch/cuda/graphs.py (BSD-3-Clause; see
# THIRD_PARTY_LICENSES/LICENSE.pytorch and PROVENANCE.md). Standalone
# adaptation: uses only public torch.cuda objects, no package-relative
# imports. The verbatim upstream reference lives in _upstream/.
# TE-derived capture and scheduling behavior is mapped in PROVENANCE.md.
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
from __future__ import annotations

import contextlib
import gc
import math
import typing
from collections.abc import Callable
from typing import overload, TYPE_CHECKING, TypeAlias, TypeVar, Union

import torch
from torch import Tensor

from ._buffers import make_weak_ref

from ._hooks import _CaptureTimeHooks, _canonicalize_capture_time_hooks

from ._quantization import _canonicalize_quantization_options

from ._te_state import (
    _register_extra_generator_states,
    _FP8ModuleState,
    _prepare_te_state_for_replay,
    _te_state_modules,
    restore_fp8_tensors,
    save_fp8_tensors,
)

if TYPE_CHECKING:
    from torch.cuda import _POOL_HANDLE

__all__ = [
    "is_graph_capturing",
    "make_graphed_callables",
    "set_capture_end",
    "set_capture_start",
]


_R = TypeVar("_R")


# ---------------------------------------------------------------------------
# Capture-state flags (from TransformerEngine #575; Apache-2.0 — see
# THIRD_PARTY_LICENSES). A process-wide flag frameworks can query to tell
# whether make_graphed_callables is currently warming up / capturing.
# ---------------------------------------------------------------------------

_IS_GRAPH_CAPTURING = False


def set_capture_start() -> None:
    """Record that graphed-callable capture has begun."""
    global _IS_GRAPH_CAPTURING
    _IS_GRAPH_CAPTURING = True


def set_capture_end() -> None:
    """Record that graphed-callable capture has ended."""
    global _IS_GRAPH_CAPTURING
    _IS_GRAPH_CAPTURING = False


def is_graph_capturing() -> bool:
    """Return whether a make_graphed_callables capture is underway."""
    return _IS_GRAPH_CAPTURING


@contextlib.contextmanager
def _graph_context_wrapper(*args: object, **kwargs: object):
    """Wrapper around ``torch.cuda.graph`` that disables the cycle collector
    during capture.

    Ported from TransformerEngine #2092: automatic garbage collection can
    destroy a CUDA graph while another graph is being captured, invalidating
    the active capture (``cudaErrorStreamCaptureInvalidated``). Contrary to
    the original drop decision (pytorch#161037), the hazard reproduces on the
    v2.11 deployment baseline (torch 2.11.0a0+a6c236b9fd1, NGC 26.03) —
    verified 2026-07-17; see tests/test_gpu_parity.py. Unlike TE's version,
    re-enabling is done in a ``finally`` so a failed capture cannot leave gc
    disabled.
    """
    gc_is_enabled = gc.isenabled()
    if gc_is_enabled:
        gc.disable()
    try:
        with torch.cuda.graph(*args, **kwargs):
            yield
    finally:
        if gc_is_enabled:
            gc.enable()


@contextlib.contextmanager
def _none_grad_context_wrapper(inputs: tuple[Tensor, ...]):
    """Temporarily clear input gradients and restore them on every exit.

    TE #2518 harvests capture-time gradients with
    ``torch.autograd.backward`` and ``input.grad`` so reentrant activation
    recomputation is supported. Clearing the slots isolates that harvesting
    from caller-owned accumulation. The ``finally`` also restores gradients
    if forward or backward capture raises.
    """
    original_input_grads = tuple(input_tensor.grad for input_tensor in inputs)
    for input_tensor in inputs:
        input_tensor.grad = None
    try:
        yield
    finally:
        for input_tensor, original_grad in zip(inputs, original_input_grads):
            input_tensor.grad = original_grad


_ModuleOrCallable: TypeAlias = Union["torch.nn.Module", Callable[..., object]]


@overload
def make_graphed_callables(
    callables: _ModuleOrCallable,
    sample_args: tuple[Tensor, ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    sample_kwargs: dict[str, object] | None = None,
    clone_param_grads_on_return: bool = True,
    retain_graph_in_backward: bool = False,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
    enabled: bool | None = None,
    calibrating: bool | None = None,
    recipe: object | None = None,
    amax_reduction_group: object | None = None,
    cache_quantized_params: bool | None = None,
    _order: list[int | float] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    _reuse_graph_input_output_buffers: bool = False,
) -> _ModuleOrCallable: ...


@overload
def make_graphed_callables(
    callables: tuple[_ModuleOrCallable, ...],
    sample_args: tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    sample_kwargs: tuple[dict[str, object], ...] | None = None,
    clone_param_grads_on_return: bool = True,
    retain_graph_in_backward: bool = False,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
    enabled: bool | tuple[bool, ...] | None = None,
    calibrating: bool | None = None,
    recipe: object | None = None,
    amax_reduction_group: object | None = None,
    cache_quantized_params: bool | None = None,
    _order: list[int | float] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    _reuse_graph_input_output_buffers: bool = False,
) -> tuple[_ModuleOrCallable, ...]: ...


def _make_graphed_callables(
    callables: _ModuleOrCallable | tuple[_ModuleOrCallable, ...],
    sample_args: tuple[Tensor, ...] | tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    sample_kwargs: dict[str, object] | tuple[dict[str, object], ...] | None = None,
    clone_param_grads_on_return: bool = True,
    retain_graph_in_backward: bool = False,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
    cache_quantized_params: bool = False,
    _quantization: object | None = None,
    _te_graph_runtime: object | None = None,
    _extra_generator_states: tuple[torch.Generator, ...] = (),
    _order: list[int | float] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    _reuse_graph_input_output_buffers: bool = False,
) -> _ModuleOrCallable | tuple[_ModuleOrCallable, ...]:
    """Helper method for `make_graphed_callables`."""
    if torch.is_autocast_enabled() and torch.is_autocast_cache_enabled():
        raise RuntimeError(
            "make_graphed_callables does not support the autocast caching. Please set `cache_enabled=False`."
        )

    just_one_callable = False

    _sample_args: tuple[tuple[Tensor, ...], ...]
    if not isinstance(callables, tuple):
        just_one_callable = True
        callables = (callables,)
        _sample_args = (typing.cast("tuple[Tensor, ...]", sample_args),)
    else:
        _sample_args = typing.cast("tuple[tuple[Tensor, ...], ...]", sample_args)

    # Inference-mode graphing (TE #1355): all callables must agree on training
    # versus inference. Plain callables have no `.training` attribute and count
    # as training, preserving the torch-native functional-callable contract.
    per_callable_training = [getattr(c, "training", True) for c in callables]
    is_training = all(per_callable_training)
    if not is_training and any(per_callable_training):
        raise RuntimeError(
            "make_graphed_callables only supports callables that are all in"
            " training or all in inference mode."
        )

    # Schedule canonicalization follows the official TE v2.16 ordered layout.
    # The no-order case deliberately keeps C4's single synthetic chunk, so
    # there remains exactly one capture implementation.
    order_was_none = _order is None
    delay_wgrad_compute = False
    if order_was_none:
        if len(_sample_args) != len(callables):
            raise ValueError(
                "Expected sample_args to have the same length as callables, "
                f"but got {len(_sample_args)} sample_args for {len(callables)} callables"
            )
        num_model_chunks = 1
        num_microbatches = 1
        _num_layers_per_chunk = [len(callables)]
        _order = [1, -1]
    else:
        if just_one_callable:
            raise ValueError(
                "_order requires a tuple of callables with per-invocation sample_args."
            )
        if not isinstance(_order, list):
            raise TypeError("_order must be a list of non-zero numbers.")
        if not _order:
            raise ValueError("_order must not be empty.")
        if not all(
            isinstance(chunk_id, (int, float))
            and not isinstance(chunk_id, bool)
            and math.isfinite(float(chunk_id))
            for chunk_id in _order
        ):
            raise ValueError("_order must contain only finite, non-zero numbers.")
        if any(chunk_id == 0 for chunk_id in _order):
            raise ValueError("_order entries must be non-zero.")

        schedule_without_wgrad: list[int] = []
        canonical_order: list[int | float] = []
        for chunk_id in _order:
            if float(chunk_id).is_integer():
                integer_chunk_id = int(chunk_id)
                schedule_without_wgrad.append(integer_chunk_id)
                canonical_order.append(integer_chunk_id)
                continue
            if chunk_id > 0 or math.ceil(chunk_id) - chunk_id != 0.5:
                raise ValueError(
                    "Fractional _order entries must be negative wgrad "
                    f"half-steps (chunk_id - 0.5), got {chunk_id}."
                )
            delay_wgrad_compute = True
            canonical_order.append(float(chunk_id))
        _order = canonical_order

        if delay_wgrad_compute and not is_training:
            raise RuntimeError("Only training mode supports backward_dw half-steps.")

        positive_chunk_ids = [
            chunk_id for chunk_id in schedule_without_wgrad if chunk_id > 0
        ]
        if not positive_chunk_ids:
            raise ValueError("_order must contain at least one forward chunk id.")
        num_model_chunks = max(positive_chunk_ids)
        if any(
            abs(chunk_id) > num_model_chunks
            for chunk_id in schedule_without_wgrad
        ) or any(
            abs(math.ceil(chunk_id)) > num_model_chunks
            for chunk_id in _order
            if not float(chunk_id).is_integer()
        ):
            raise ValueError(
                f"Invalid _order {_order}: chunk ids must be within"
                f" [-{num_model_chunks}, {num_model_chunks}]."
            )
        num_microbatches = (
            len(schedule_without_wgrad) // num_model_chunks // 2
        )
        expected_order_length = num_model_chunks * num_microbatches * 2
        if (
            num_microbatches == 0
            or expected_order_length != len(schedule_without_wgrad)
        ):
            raise ValueError(
                "Invalid _order: expected num_model_chunks "
                f"({num_model_chunks}) * num_microbatches ({num_microbatches})"
                " * 2 == len(_order without wgrad half-steps) "
                f"({len(schedule_without_wgrad)})."
            )
        for chunk_id in range(1, num_model_chunks + 1):
            forward_count = schedule_without_wgrad.count(chunk_id)
            backward_count = schedule_without_wgrad.count(-chunk_id)
            if (
                forward_count != num_microbatches
                or backward_count != num_microbatches
            ):
                raise ValueError(
                    f"Invalid _order: chunk {chunk_id} must appear exactly"
                    f" {num_microbatches} times forward ({forward_count}) and"
                    f" backward ({backward_count})."
                )

        if delay_wgrad_compute and _num_layers_per_chunk is None:
            raise ValueError(
                "_num_layers_per_chunk must be provided when _order contains "
                "wgrad half-steps."
            )
        if _num_layers_per_chunk is None:
            invocation_groups = num_model_chunks * num_microbatches
            if (
                len(_sample_args) < invocation_groups
                or len(_sample_args) % invocation_groups != 0
            ):
                raise ValueError(
                    "Cannot derive layers per chunk: len(sample_args) must be"
                    f" a positive multiple of {invocation_groups}; got"
                    f" {len(_sample_args)}. Pass _num_layers_per_chunk for"
                    " uneven chunks."
                )
            num_layers = len(_sample_args) // invocation_groups
            _num_layers_per_chunk = [num_layers] * num_model_chunks
        elif isinstance(_num_layers_per_chunk, int) and not isinstance(
            _num_layers_per_chunk, bool
        ):
            if _num_layers_per_chunk <= 0:
                raise ValueError("_num_layers_per_chunk entries must be positive.")
            _num_layers_per_chunk = [_num_layers_per_chunk] * num_model_chunks
        else:
            if not isinstance(_num_layers_per_chunk, list):
                raise TypeError(
                    "_num_layers_per_chunk must be an int, a list of ints, or None."
                )
            if len(_num_layers_per_chunk) != num_model_chunks:
                raise ValueError(
                    "If _num_layers_per_chunk is provided, it must be an"
                    f" integer or a list of {num_model_chunks} integers, but"
                    f" got {_num_layers_per_chunk}."
                )
            if not all(
                isinstance(num_layers, int)
                and not isinstance(num_layers, bool)
                and num_layers > 0
                for num_layers in _num_layers_per_chunk
            ):
                raise ValueError(
                    "_num_layers_per_chunk entries must be positive integers."
                )
            _num_layers_per_chunk = list(_num_layers_per_chunk)

        if delay_wgrad_compute and any(
            num_layers != 1 for num_layers in _num_layers_per_chunk
        ):
            raise ValueError(
                "Each model chunk must have exactly one layer when _order "
                "contains wgrad half-steps."
            )

        total_num_layers = sum(_num_layers_per_chunk)
        if len(callables) != total_num_layers:
            raise ValueError(
                f"Callables should have {total_num_layers} entries when"
                f" _order is provided, but got {len(callables)}."
            )
        expected_sample_args = total_num_layers * num_microbatches
        if len(_sample_args) != expected_sample_args:
            raise ValueError(
                f"Expected {expected_sample_args} sample_args for _order,"
                f" but got {len(_sample_args)}."
            )

    _prefix_num_layers = [0]
    for num_layers in _num_layers_per_chunk:
        _prefix_num_layers.append(_prefix_num_layers[-1] + num_layers)

    # Keyword inputs (TE #945). Keep capture-time top-level key order so replay
    # is independent of the caller's keyword order.
    _sample_kwargs: tuple[dict[str, object], ...]
    if sample_kwargs is None:
        _sample_kwargs = tuple({} for _ in _sample_args)
    elif just_one_callable:
        if not isinstance(sample_kwargs, dict):
            raise TypeError(
                "With a single callable, sample_kwargs must be a dict, got"
                f" {type(sample_kwargs).__name__}."
            )
        _sample_kwargs = (sample_kwargs,)
    else:
        if not isinstance(sample_kwargs, tuple) or not all(
            isinstance(kwargs, dict) for kwargs in sample_kwargs
        ):
            raise TypeError(
                "With a tuple of callables, sample_kwargs must be a tuple of dicts."
            )
        _sample_kwargs = sample_kwargs
    if len(_sample_kwargs) != len(_sample_args):
        if order_was_none:
            raise ValueError(
                "Expected sample_kwargs to have the same length as callables, "
                f"but got {len(_sample_kwargs)} sample_kwargs for"
                f" {len(callables)} callables"
            )
        raise ValueError(
            "With _order, sample_kwargs and sample_args must have the same"
            f" length, but got {len(_sample_kwargs)} and {len(_sample_args)}."
        )
    if not all(
        isinstance(key, str) for kwargs in _sample_kwargs for key in kwargs
    ):
        raise TypeError("sample_kwargs keys must all be strings.")
    replay_control_keys = {
        "cuda_graph_stream",
        "cuda_graph_event",
        "is_first_microbatch",
    }
    for invocation_idx, kwargs in enumerate(_sample_kwargs):
        conflicts = sorted(replay_control_keys.intersection(kwargs))
        if conflicts:
            raise ValueError(
                "sample_kwargs contains reserved replay-control keys for "
                f"invocation {invocation_idx}: {conflicts}. Pass them only "
                "when replaying the returned graphed callable."
            )

    # Static input reuse follows the TE #1234 schedule-lifetime queue. A
    # backward makes one microbatch worth of a chunk's samples available; a
    # later compatible forward may then point at those same input tensors.
    # Include pytree structure in the project-owned signature so C6 nested
    # kwargs cannot be aliased to a structurally different invocation.
    if _reuse_graph_input_output_buffers:
        if order_was_none:
            raise ValueError(
                "`_order` must be provided when "
                "`_reuse_graph_input_output_buffers` is True."
            )
        if not is_training:
            raise RuntimeError(
                "`_reuse_graph_input_output_buffers` is only available in "
                "training mode."
            )

        def _tensor_signature(tensor: Tensor) -> tuple[object, ...]:
            return (tensor.shape, tensor.dtype, tensor.layout)

        def _sample_signature(
            args: tuple[Tensor, ...], kwargs: dict[str, object]
        ) -> tuple[object, ...]:
            arg_leaves, arg_spec = torch.utils._pytree.tree_flatten(args)
            kwarg_entries = []
            for key in sorted(kwargs):
                kwarg_leaves, kwarg_spec = torch.utils._pytree.tree_flatten(
                    kwargs[key]
                )
                if not all(isinstance(leaf, Tensor) for leaf in kwarg_leaves):
                    raise AssertionError(
                        "In the beta API, sample_args and sample_kwargs for "
                        "each callable must contain only Tensors. Other types "
                        "are not allowed."
                    )
                kwarg_entries.append(
                    (
                        key,
                        repr(kwarg_spec),
                        tuple(_tensor_signature(leaf) for leaf in kwarg_leaves),
                    )
                )
            if not all(isinstance(leaf, Tensor) for leaf in arg_leaves):
                raise AssertionError(
                    "In the beta API, sample_args and sample_kwargs for each "
                    "callable must contain only Tensors. Other types are not "
                    "allowed."
                )
            return (
                repr(arg_spec),
                tuple(_tensor_signature(leaf) for leaf in arg_leaves),
                tuple(kwarg_entries),
            )

        sample_args_mut = list(_sample_args)
        sample_kwargs_mut = list(_sample_kwargs)
        forward_sample_queues: dict[
            int, list[tuple[tuple[object, ...], int]]
        ] = {}
        consumed_sample_queues: dict[
            tuple[object, ...], list[int]
        ] = {}
        forward_indices = [0] * num_model_chunks
        for chunk_id in _order:
            model_chunk = abs(math.ceil(chunk_id)) - 1
            if chunk_id > 0:
                sample_start_idx = (
                    _prefix_num_layers[model_chunk] * num_microbatches
                    + forward_indices[model_chunk]
                    * _num_layers_per_chunk[model_chunk]
                )
                forward_sample_indices = range(
                    sample_start_idx,
                    sample_start_idx + _num_layers_per_chunk[model_chunk],
                )
                chunk_queue = forward_sample_queues.setdefault(model_chunk, [])
                for invocation_idx in forward_sample_indices:
                    sample_key = _sample_signature(
                        sample_args_mut[invocation_idx],
                        sample_kwargs_mut[invocation_idx],
                    )
                    chunk_queue.append((sample_key, invocation_idx))
                    consumed_queue = consumed_sample_queues.get(sample_key)
                    if consumed_queue:
                        reuse_idx = consumed_queue.pop(0)
                        sample_args_mut[invocation_idx] = sample_args_mut[
                            reuse_idx
                        ]
                        sample_kwargs_mut[invocation_idx] = sample_kwargs_mut[
                            reuse_idx
                        ]
                forward_indices[model_chunk] += 1
            elif not float(chunk_id).is_integer():
                # TE #2376: a delayed-wgrad half-step consumes no forward
                # input surface and therefore changes no reuse queue.
                continue
            else:
                chunk_queue = forward_sample_queues.get(model_chunk, [])
                num_consumed = min(
                    len(chunk_queue), _num_layers_per_chunk[model_chunk]
                )
                for sample_key, invocation_idx in chunk_queue[:num_consumed]:
                    consumed_sample_queues.setdefault(sample_key, []).append(
                        invocation_idx
                    )
                forward_sample_queues[model_chunk] = chunk_queue[num_consumed:]

        _sample_args = tuple(sample_args_mut)
        _sample_kwargs = tuple(sample_kwargs_mut)

    per_callable_kwargs_keys = [list(kwargs) for kwargs in _sample_kwargs]
    per_callable_capture_time_hooks = _canonicalize_capture_time_hooks(
        len(callables), capture_time_hooks
    )

    def _run_capture_time_hooks(callable_idx: int, hook_kind: str) -> None:
        func = callables[callable_idx]
        for hook in per_callable_capture_time_hooks[callable_idx].get(
            hook_kind, {}
        ).values():
            if hook(func) is not None:
                raise RuntimeError(
                    f"capture_time_hooks {hook_kind} must return None."
                )

    for c in callables:
        if isinstance(c, torch.nn.Module):
            if not (
                len(c._backward_hooks) == 0
                and len(c._backward_pre_hooks) == 0
                and len(c._forward_hooks) == 0
                and len(c._forward_pre_hooks) == 0
            ):
                raise AssertionError(
                    "Modules must not have hooks registered at the time they are passed. However, registering hooks "
                    + "on modules after passing them through make_graphed_callables is allowed."
                )
            if not all(b.requires_grad is False for b in c.buffers()):
                raise AssertionError(
                    "In any :class:`~torch.nn.Module` passed to "
                    + ":func:`~make_graphed_callables`, only parameters may be trainable. All buffers must have "
                    + "``requires_grad=False``."
                )

    flatten_sample_args = []
    per_callable_args_specs = []
    per_callable_kwargs_specs = []
    for args, kwargs, kwargs_keys in zip(
        _sample_args, _sample_kwargs, per_callable_kwargs_keys
    ):
        flatten_arg, args_spec = torch.utils._pytree.tree_flatten(args)
        flatten_kwarg, kwargs_spec = torch.utils._pytree.tree_flatten(
            [kwargs[key] for key in kwargs_keys]
        )
        flatten_input = flatten_arg + flatten_kwarg
        flatten_sample_args.append(tuple(flatten_input))
        per_callable_args_specs.append(args_spec)
        per_callable_kwargs_specs.append(kwargs_spec)
        if not all(isinstance(arg, torch.Tensor) for arg in flatten_input):
            raise AssertionError(
                "In the beta API, sample_args and sample_kwargs "
                + "for each callable must contain only Tensors. Other types are not allowed."
            )

    # These arrays are per invocation, not merely per original callable. Their
    # layout is chunk-major, then microbatch, then layer, matching TE v2.16.
    per_callable_len_user_args = [len(args) for args in flatten_sample_args]
    per_callable_module_params = []
    for m_chunk in range(num_model_chunks):
        for _ in range(num_microbatches):
            for l_no in range(_num_layers_per_chunk[m_chunk]):
                callable_idx = _prefix_num_layers[m_chunk] + l_no
                callable_for_invocation = callables[callable_idx]
                per_callable_module_params.append(
                    tuple(callable_for_invocation.parameters())
                    if isinstance(callable_for_invocation, torch.nn.Module)
                    else ()
                )
    per_callable_static_input_surfaces = [
        flatten_sample_args[i] + per_callable_module_params[i]
        for i in range(len(_sample_args))
    ]
    # Capture will use a parameter-filtered surface after the first complete
    # warmup schedule.  Keep the original full surfaces for every warmup so a
    # later iteration cannot silently change which parameters participate.
    warmup_static_input_surfaces = tuple(per_callable_static_input_surfaces)

    # Backward-based harvesting reads ``input.grad``. Autograd only populates
    # that field for leaves, or for non-leaves on which retain_grad() was
    # explicitly requested. Diagnose an unsupported sample before CUDA use.
    for static_input_surface, len_user_args in zip(
        per_callable_static_input_surfaces, per_callable_len_user_args
    ):
        for sample_input in static_input_surface[:len_user_args]:
            if sample_input.requires_grad and not (
                sample_input.is_leaf or sample_input.retains_grad
            ):
                raise RuntimeError(
                    "Sample inputs that require grad must be leaf tensors or"
                    " have retain_grad() set: backward-based gradient"
                    " harvesting reads input.grad. Pass a detached leaf, for"
                    " example x.detach().clone().requires_grad_(True)."
                )

    def _check_unused_grad_inputs(
        grad_inputs: tuple[Tensor | None, ...],
        num_required_grad_user_inputs: int,
    ) -> None:
        """Preserve the unused-input error for the user-provided surface.

        C12 deliberately excludes module parameters: TE #1234 removes
        no-gradient parameters after the first complete warmup schedule
        instead of rejecting a module that owns one.
        """
        if not allow_unused_input and any(
            grad is None
            for grad in grad_inputs[:num_required_grad_user_inputs]
        ):
            raise RuntimeError(
                "One of the differentiated Tensors appears to not have been"
                " used in the graph. Set allow_unused_input=True if this is"
                " the desired behavior."
            )

    def _returned_param_grad_clone_slots(
        static_grad_inputs: tuple[Tensor | None, ...],
        module_params: tuple[torch.nn.Parameter, ...],
    ) -> tuple[bool, ...]:
        """Identify returned parameter gradients that require safe clones."""
        if not clone_param_grads_on_return:
            return (False,) * len(static_grad_inputs)
        module_param_start = len(static_grad_inputs) - len(module_params)
        return tuple(
            index >= module_param_start
            and not getattr(
                module_params[index - module_param_start],
                "skip_backward_post_hook",
                False,
            )
            for index in range(len(static_grad_inputs))
        )

    quantization_manager = None
    if _te_graph_runtime is not None:
        quantization_manager = _te_graph_runtime.FP8GlobalStateManager
    elif _quantization is not None:
        quantization_manager = getattr(_quantization, "FP8GlobalStateManager")
    if cache_quantized_params:
        if quantization_manager is None:
            raise AssertionError(
                "cache_quantized_params requires the TE quantization runtime."
            )
        quantization_state = quantization_manager.quantization_state
        if quantization_state.skip_fp8_weight_update_tensor is None:
            quantization_state.skip_fp8_weight_update_tensor = torch.empty(
                1, dtype=torch.float32, device="cuda"
            )
        quantization_state.skip_fp8_weight_update_tensor.fill_(False)

    fwd_graphs = [torch.cuda.CUDAGraph() for _ in _sample_args]
    bwd_graphs = [torch.cuda.CUDAGraph() for _ in _sample_args]
    bwd_dw_graphs = [torch.cuda.CUDAGraph() for _ in _sample_args]
    graph_callables: list[_ModuleOrCallable | None] = [None] * len(_sample_args)
    _register_extra_generator_states(
        fwd_graphs,
        bwd_graphs,
        bwd_dw_graphs,
        _extra_generator_states,
    )

    # TE #1948/#1951, kept import-free: forward-time hook discovery records
    # only modules that expose the delayed-weight-gradient protocol. Fused
    # containers execute BasicOperations without calling their Module hooks,
    # so their initialized `_module_groups[*]._basic_ops` are traversed from
    # the container hook instead of importing TE types.
    visited_dw_modules: dict[int, set[torch.nn.Module]] = {}
    visited_te_state_modules: dict[int, set[torch.nn.Module]] = {}
    need_bwd_dw_graph: dict[int, bool] = {}

    def _dw_protocol_modules(
        module: torch.nn.Module,
    ) -> tuple[torch.nn.Module, ...]:
        modules: list[torch.nn.Module] = []
        if hasattr(module, "need_backward_dw") and hasattr(
            module, "backward_dw"
        ):
            modules.append(module)
        module_groups = getattr(module, "_module_groups", None)
        if module_groups is not None:
            for module_group in module_groups:
                for basic_op in getattr(module_group, "_basic_ops", ()):
                    if hasattr(basic_op, "need_backward_dw") and hasattr(
                        basic_op, "backward_dw"
                    ):
                        modules.append(basic_op)
        return tuple(modules)

    # Protocol discovery and its eager wgrad flush happen during warmup in
    # official TE. Reject the otherwise obscure missing-dictionary failure
    # before capture when zero warmup is requested for a discoverable delayed
    # module (or a fused container whose BasicOperations appear on first use).
    if num_warmup_iters <= 0:
        if delay_wgrad_compute:
            raise RuntimeError(
                "backward_dw half-step schedules require num_warmup_iters >= 1 "
                "for protocol discovery and wgrad warmup."
            )
        for func in callables:
            if not isinstance(func, torch.nn.Module):
                continue
            if any(
                _dw_protocol_modules(module)
                or hasattr(module, "_module_groups")
                for module in func.modules()
            ):
                raise RuntimeError(
                    "backward_dw protocol modules and fused containers require "
                    "num_warmup_iters >= 1 for protocol discovery and wgrad "
                    "warmup."
                )

    mempool = torch.cuda.graph_pool_handle() if pool is None else pool

    # ------------------------------------------------------------------
    # Single ordered backbone. `_order=None` was canonicalized above to one
    # chunk and one microbatch; a supplied order uses the same loops with real
    # chunk and microbatch counts. There is no legacy no-order implementation.
    # ------------------------------------------------------------------

    def _callable_idx(m_chunk: int, l_no: int) -> int:
        return _prefix_num_layers[m_chunk] + l_no

    def _invocation_idx(m_chunk: int, microbatch: int, l_no: int) -> int:
        return (_prefix_num_layers[m_chunk] * num_microbatches) + (
            microbatch * _num_layers_per_chunk[m_chunk] + l_no
        )

    def _run_warmup_forward(
        invocation_idx: int, callable_idx: int
    ) -> list[Tensor | None]:
        """Run one scheduled warmup forward and return its output leaves."""
        func = callables[callable_idx]
        args = _sample_args[invocation_idx]
        kwargs = _sample_kwargs[invocation_idx]
        _run_capture_time_hooks(callable_idx, "forward_pre_hooks")

        def _discover_protocols(
            module: torch.nn.Module,
            _inputs: tuple[object, ...],
            _outputs: object,
        ) -> None:
            modules = _dw_protocol_modules(module)
            if modules:
                visited_dw_modules.setdefault(invocation_idx, set()).update(
                    modules
                )
            state_modules = _te_state_modules(module, _te_graph_runtime)
            if state_modules:
                visited_te_state_modules.setdefault(
                    invocation_idx, set()
                ).update(state_modules)

        discovery_handles = (
            [
                module.register_forward_hook(_discover_protocols)
                for module in func.modules()
            ]
            if isinstance(func, torch.nn.Module)
            else []
        )
        try:
            raw_outputs = func(*args, **kwargs)
        finally:
            for handle in discovery_handles:
                handle.remove()
        _run_capture_time_hooks(callable_idx, "forward_hooks")
        outputs = torch.utils._pytree.tree_leaves(raw_outputs)
        del raw_outputs
        return outputs

    def _run_warmup_backward(
        invocation_idx: int,
        callable_idx: int,
        outputs: list[Tensor | None],
        warmup_iter: int,
    ) -> bool:
        """Run one scheduled dgrad step and report whether wgrad is pending."""
        outputs_grad = tuple(
            output
            for output in outputs
            if output is not None and output.requires_grad
        )
        if not is_training or len(outputs_grad) == 0:
            return False
        static_input_surface = warmup_static_input_surfaces[invocation_idx]
        num_required_grad_user_inputs = sum(
            input_tensor.requires_grad
            for input_tensor in static_input_surface[
                : per_callable_len_user_args[invocation_idx]
            ]
        )
        _run_capture_time_hooks(callable_idx, "backward_pre_hooks")
        inputs = tuple(
            input_tensor
            for input_tensor in static_input_surface
            if input_tensor.requires_grad
        )
        grad_outputs = tuple(torch.empty_like(output) for output in outputs_grad)
        with _none_grad_context_wrapper(inputs):
            torch.autograd.backward(outputs_grad, grad_tensors=grad_outputs)
            grad_inputs = tuple(input_tensor.grad for input_tensor in inputs)
        _run_capture_time_hooks(callable_idx, "backward_hooks")
        _check_unused_grad_inputs(grad_inputs, num_required_grad_user_inputs)

        # TE #1234: unused module parameters must not remain inputs of the
        # custom autograd Function, or replay would spuriously invoke their
        # hooks with None. Discover the participating subset during the first
        # complete schedule, then require exactly that subset in later ones.
        module_params_with_grad = tuple(
            input_tensor
            for input_index, input_tensor in enumerate(inputs)
            if input_index >= num_required_grad_user_inputs
            and grad_inputs[input_index] is not None
        )
        expected_module_params = per_callable_module_params[invocation_idx]
        if warmup_iter == 0:
            per_callable_module_params[invocation_idx] = module_params_with_grad
            per_callable_static_input_surfaces[invocation_idx] = (
                flatten_sample_args[invocation_idx] + module_params_with_grad
            )
        elif len(module_params_with_grad) != len(expected_module_params) or any(
            actual is not expected
            for actual, expected in zip(
                module_params_with_grad, expected_module_params
            )
        ):
            raise RuntimeError(
                "The module parameter set used by warmup changed after the "
                "first complete schedule."
            )

        need_backward_dw = False
        for module in visited_dw_modules.get(invocation_idx, set()):
            if module.need_backward_dw():
                need_backward_dw = True
                if order_was_none:
                    # The synthetic compatibility schedule has no public
                    # half-step, so preserve TE's immediate eager flush.
                    module.backward_dw()
        need_bwd_dw_graph[invocation_idx] = (
            need_bwd_dw_graph.get(invocation_idx, False) or need_backward_dw
        )
        del grad_inputs, grad_outputs, inputs, outputs_grad
        return need_backward_dw

    # Note: if warmup/capture raises, the flag stays set — this matches
    # TransformerEngine's behavior (no try/finally there either); a failed
    # capture is not a recoverable state for the process.
    set_capture_start()

    # Warmup
    # Hopefully prevents cudnn benchmarking and other lazy-initialization cuda work
    # from ending up in any captures.
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        if pre_warmup_hook is not None:
            pre_warmup_hook()
        for warmup_iter in range(num_warmup_iters):
            # TE PR #2831: each warmup iteration follows the same complete
            # schedule as capture instead of warming one invocation N times.
            warmup_outputs: dict[int, list[Tensor | None]] = {}
            fwd_idx = [0] * num_model_chunks
            bwd_idx = [0] * num_model_chunks
            pending_wgrad_invocations: list[list[int]] = [
                [] for _ in range(num_model_chunks)
            ]
            for c_id in _order:
                if c_id > 0:
                    m_chunk = c_id - 1
                    for l_no in range(_num_layers_per_chunk[m_chunk]):
                        invocation_idx = _invocation_idx(
                            m_chunk, fwd_idx[m_chunk], l_no
                        )
                        callable_idx = _callable_idx(m_chunk, l_no)
                        warmup_outputs[invocation_idx] = _run_warmup_forward(
                            invocation_idx, callable_idx
                        )
                    fwd_idx[m_chunk] += 1
                    continue

                if not float(c_id).is_integer():
                    m_chunk = -math.ceil(c_id) - 1
                    pending = pending_wgrad_invocations[m_chunk]
                    if not pending:
                        raise ValueError(
                            f"Invalid _order: wgrad half-step {c_id} has no "
                            "corresponding delayed-wgrad backward."
                        )
                    if len(pending) != 1:
                        raise ValueError(
                            "Invalid _order: each wgrad half-step must "
                            "correspond to exactly one delayed-wgrad layer."
                        )
                    invocation_idx = pending.pop()
                    for module in visited_dw_modules.get(invocation_idx, set()):
                        if module.need_backward_dw():
                            module.backward_dw()
                    continue

                m_chunk = -int(c_id) - 1
                if pending_wgrad_invocations[m_chunk]:
                    raise ValueError(
                        "Invalid _order: a wgrad half-step must follow each "
                        f"backward of chunk {m_chunk + 1} before its next "
                        "backward."
                    )
                for l_no in reversed(range(_num_layers_per_chunk[m_chunk])):
                    invocation_idx = _invocation_idx(
                        m_chunk, bwd_idx[m_chunk], l_no
                    )
                    callable_idx = _callable_idx(m_chunk, l_no)
                    outputs = warmup_outputs.pop(invocation_idx, None)
                    if outputs is None:
                        raise ValueError(
                            f"Invalid _order: backward for chunk {m_chunk + 1},"
                            f" microbatch {bwd_idx[m_chunk]} is scheduled before"
                            " its forward."
                        )
                    if _run_warmup_backward(
                        invocation_idx, callable_idx, outputs, warmup_iter
                    ) and not order_was_none:
                        pending_wgrad_invocations[m_chunk].append(
                            invocation_idx
                        )
                    del outputs
                bwd_idx[m_chunk] += 1
            if warmup_outputs:
                raise RuntimeError(
                    "Warmup schedule left forward outputs without matching backward steps."
                )
            missing_wgrad_steps = {
                model_chunk + 1: len(pending)
                for model_chunk, pending in enumerate(
                    pending_wgrad_invocations
                )
                if pending
            }
            if missing_wgrad_steps:
                raise ValueError(
                    "Invalid _order: delayed-wgrad backward count does not "
                    f"match wgrad half-step count: {missing_wgrad_steps}."
                )
        if post_warmup_hook is not None:
            post_warmup_hook()

    torch.cuda.synchronize()

    # TE #2376 pairs each delayed dgrad invocation with exactly one later
    # half-step. This project intentionally uses the stricter MCore ordering:
    # a chunk's delayed wgrad must be scheduled before that chunk's next
    # backward, making the mapping deterministic instead of relying on counts.
    wgrad_invocation_by_schedule_pos: dict[int, int] = {}
    if not order_was_none and is_training:
        validation_bwd_indices = [0] * num_model_chunks
        pending_wgrad_invocations: list[list[int]] = [
            [] for _ in range(num_model_chunks)
        ]
        for schedule_pos, chunk_id in enumerate(_order):
            if float(chunk_id).is_integer():
                integer_chunk_id = int(chunk_id)
                if integer_chunk_id > 0:
                    continue
                model_chunk = -integer_chunk_id - 1
                if pending_wgrad_invocations[model_chunk]:
                    raise ValueError(
                        "Invalid _order: a wgrad half-step must follow each "
                        f"backward of chunk {model_chunk + 1} before its next "
                        "backward."
                    )
                for layer_no in reversed(
                    range(_num_layers_per_chunk[model_chunk])
                ):
                    invocation_idx = _invocation_idx(
                        model_chunk,
                        validation_bwd_indices[model_chunk],
                        layer_no,
                    )
                    if need_bwd_dw_graph.get(invocation_idx, False):
                        pending_wgrad_invocations[model_chunk].append(
                            invocation_idx
                        )
                validation_bwd_indices[model_chunk] += 1
                continue

            model_chunk = -math.ceil(chunk_id) - 1
            pending = pending_wgrad_invocations[model_chunk]
            if not pending:
                raise ValueError(
                    f"Invalid _order: wgrad half-step {chunk_id} has no "
                    "corresponding delayed-wgrad backward."
                )
            if len(pending) != 1:
                raise ValueError(
                    "Invalid _order: each wgrad half-step must correspond to "
                    "exactly one delayed-wgrad layer."
                )
            wgrad_invocation_by_schedule_pos[schedule_pos] = pending.pop()

        missing_wgrad_steps = {
            model_chunk + 1: len(pending)
            for model_chunk, pending in enumerate(pending_wgrad_invocations)
            if pending
        }
        if missing_wgrad_steps:
            raise ValueError(
                "Invalid _order: delayed-wgrad backward count does not match "
                f"wgrad half-step count: {missing_wgrad_steps}."
            )

    # All captures share a mempool. Capture every pass in the exact supplied
    # schedule so later replay in that order cannot corrupt live allocations.
    per_callable_static_outputs: list = [None] * len(_sample_args)
    per_callable_output_unflatten_spec: list = [None] * len(_sample_args)
    per_callable_static_grad_outputs: list = [None] * len(_sample_args)
    per_callable_static_grad_inputs: list = [None] * len(_sample_args)
    per_callable_clone_slots: list[tuple[bool, ...] | None] = [None] * len(
        _sample_args
    )
    static_grad_outputs_by_signature: dict[
        tuple[tuple[object, ...], ...], tuple[Tensor | None, ...]
    ] = {}
    previous_chunk_last_callable_bwd_idx: int | None = None
    fwd_idx = [0] * num_model_chunks
    bwd_idx = [0] * num_model_chunks
    for schedule_pos, c_id in enumerate(_order):
        if c_id > 0:
            # Capture forward graphs for chunk c_id-1, microbatch fwd_idx.
            m_chunk = c_id - 1
            for l_no in range(_num_layers_per_chunk[m_chunk]):
                callable_idx = _callable_idx(m_chunk, l_no)
                func = callables[callable_idx]
                per_callable_fwd_idx = _invocation_idx(
                    m_chunk, fwd_idx[m_chunk], l_no
                )
                args = _sample_args[per_callable_fwd_idx]
                kwargs = _sample_kwargs[per_callable_fwd_idx]
                fwd_graph = fwd_graphs[per_callable_fwd_idx]
                _run_capture_time_hooks(callable_idx, "forward_pre_hooks")
                with _graph_context_wrapper(fwd_graph, pool=mempool):
                    func_outputs = func(*args, **kwargs)
                _run_capture_time_hooks(callable_idx, "forward_hooks")

                flatten_outputs, spec = torch.utils._pytree.tree_flatten(
                    func_outputs
                )
                per_callable_static_outputs[per_callable_fwd_idx] = tuple(
                    flatten_outputs
                )
                per_callable_output_unflatten_spec[per_callable_fwd_idx] = spec
                graph_callables[per_callable_fwd_idx] = func
            fwd_idx[m_chunk] += 1
        elif not float(c_id).is_integer():
            # Capture the delayed weight-gradient graph at its explicit
            # half-step, after the matching dgrad capture and before the next
            # backward of this chunk.
            per_callable_bwd_idx = wgrad_invocation_by_schedule_pos[
                schedule_pos
            ]
            bwd_dw_graph = bwd_dw_graphs[per_callable_bwd_idx]
            with _graph_context_wrapper(bwd_dw_graph, pool=mempool):
                for module in visited_dw_modules.get(
                    per_callable_bwd_idx, set()
                ):
                    if module.need_backward_dw():
                        module.backward_dw()
        else:
            # Capture backward graphs for chunk -c_id-1, microbatch bwd_idx,
            # layers in reverse.
            m_chunk = -int(c_id) - 1
            previous_per_callable_bwd_idx: int | None = None
            for l_no in reversed(range(_num_layers_per_chunk[m_chunk])):
                per_callable_bwd_idx = _invocation_idx(
                    m_chunk, bwd_idx[m_chunk], l_no
                )
                static_input_surface = per_callable_static_input_surfaces[
                    per_callable_bwd_idx
                ]
                static_outputs = per_callable_static_outputs[per_callable_bwd_idx]
                if static_outputs is None:
                    raise ValueError(
                        f"Invalid _order: backward for chunk {m_chunk + 1},"
                        f" microbatch {bwd_idx[m_chunk]} is scheduled before"
                        " its forward."
                    )
                bwd_graph = bwd_graphs[per_callable_bwd_idx]

                # Preserve output slots, including None and tensors that do
                # not require grad. Under reuse, grad outputs with identical
                # flattened slot signatures share buffers (TE #1992). Slot
                # markers prevent unrelated output pytrees from colliding.
                grad_output_signature = tuple(
                    ("none",)
                    if output is None
                    else (
                        "grad",
                        output.shape,
                        output.dtype,
                        output.layout,
                    )
                    if output.requires_grad
                    else ("no_grad",)
                    for output in static_outputs
                )
                if (
                    _reuse_graph_input_output_buffers
                    and grad_output_signature
                    in static_grad_outputs_by_signature
                ):
                    static_grad_outputs = static_grad_outputs_by_signature[
                        grad_output_signature
                    ]
                else:
                    static_grad_outputs = tuple(
                        torch.empty_like(output)
                        if output is not None and output.requires_grad
                        else None
                        for output in static_outputs
                    )
                    if _reuse_graph_input_output_buffers:
                        static_grad_outputs_by_signature[
                            grad_output_signature
                        ] = static_grad_outputs

                outputs_grad = tuple(
                    o
                    for o in static_outputs
                    if o is not None and o.requires_grad
                )
                grad_inputs = None
                if is_training and len(outputs_grad) > 0:
                    callable_idx = _callable_idx(m_chunk, l_no)
                    _run_capture_time_hooks(callable_idx, "backward_pre_hooks")
                    num_required_grad_user_inputs = sum(
                        input_tensor.requires_grad
                        for input_tensor in static_input_surface[
                            : per_callable_len_user_args[per_callable_bwd_idx]
                        ]
                    )
                    inputs = tuple(
                        i for i in static_input_surface if i.requires_grad
                    )
                    with _none_grad_context_wrapper(inputs), _graph_context_wrapper(
                        bwd_graph, pool=mempool
                    ):
                        torch.autograd.backward(
                            outputs_grad,
                            grad_tensors=tuple(
                                o for o in static_grad_outputs if o is not None
                            ),
                            retain_graph=retain_graph_in_backward,
                        )
                        grad_inputs = tuple(
                            input_tensor.grad for input_tensor in inputs
                        )
                    _run_capture_time_hooks(callable_idx, "backward_hooks")
                    _check_unused_grad_inputs(
                        grad_inputs, num_required_grad_user_inputs
                    )

                # Constructs a tuple suitable for returning from Graphed.backward:
                # Pads out the actually-needed grads with Nones in gradient slots
                # for inputs that don't require grad.
                static_grad_inputs = []
                grad_idx = 0
                for arg in static_input_surface:
                    if arg.requires_grad and grad_inputs is not None:
                        static_grad_inputs.append(grad_inputs[grad_idx])
                        grad_idx += 1
                    else:
                        static_grad_inputs.append(None)  # type: ignore[arg-type]

                per_callable_static_grad_outputs[
                    per_callable_bwd_idx
                ] = static_grad_outputs
                per_callable_static_grad_inputs[per_callable_bwd_idx] = tuple(
                    static_grad_inputs
                )
                clone_slots = _returned_param_grad_clone_slots(
                    per_callable_static_grad_inputs[per_callable_bwd_idx],
                    per_callable_module_params[per_callable_bwd_idx],
                )
                per_callable_clone_slots[
                    per_callable_bwd_idx
                ] = clone_slots

                # Once capture has consumed these graph-owned tensors, retain
                # only non-owning views so the shared pool may recycle their
                # allocations (TE #1234 with #2018/#2426 lifetime fixes).
                if _reuse_graph_input_output_buffers:
                    per_callable_static_outputs[
                        per_callable_bwd_idx
                    ] = make_weak_ref(
                        per_callable_static_outputs[per_callable_bwd_idx]
                    )

                    static_grad_inputs_for_invocation = (
                        per_callable_static_grad_inputs[
                            per_callable_bwd_idx
                        ]
                    )
                    per_callable_static_grad_inputs[
                        per_callable_bwd_idx
                    ] = tuple(
                        make_weak_ref(grad_input)
                        if clone_slots[index] and grad_input is not None
                        else grad_input
                        for index, grad_input in enumerate(
                            static_grad_inputs_for_invocation
                        )
                    )

                    if previous_per_callable_bwd_idx is not None:
                        previous_idx = previous_per_callable_bwd_idx
                        per_callable_static_grad_inputs[
                            previous_idx
                        ] = make_weak_ref(
                            per_callable_static_grad_inputs[previous_idx]
                        )
                    previous_per_callable_bwd_idx = per_callable_bwd_idx

                    if l_no == 0:
                        if previous_chunk_last_callable_bwd_idx is not None:
                            previous_idx = (
                                previous_chunk_last_callable_bwd_idx
                            )
                            per_callable_static_grad_inputs[
                                previous_idx
                            ] = make_weak_ref(
                                per_callable_static_grad_inputs[previous_idx]
                            )
                        previous_chunk_last_callable_bwd_idx = (
                            per_callable_bwd_idx
                        )

                # The synthetic no-order schedule keeps the official trivial
                # behavior inside this same ordered backbone: capture wgrad
                # immediately after its invocation's dgrad graph.
                if order_was_none and need_bwd_dw_graph.get(
                    per_callable_bwd_idx, False
                ):
                    with _graph_context_wrapper(
                        bwd_dw_graphs[per_callable_bwd_idx], pool=mempool
                    ):
                        for module in visited_dw_modules.get(
                            per_callable_bwd_idx, set()
                        ):
                            if module.need_backward_dw():
                                module.backward_dw()
            bwd_idx[m_chunk] += 1
    # Now for every per_callable list, per_callable_*[i] holds the stuff for the ith callable.

    set_capture_end()

    def make_graphed_autograd_function(
        fwd_graph: torch.cuda.CUDAGraph,
        bwd_graph: torch.cuda.CUDAGraph,
        module_params: tuple[torch.nn.Parameter, ...],
        len_user_args: int,
        kwargs_keys: list[str],
        args_spec: torch.utils._pytree.TreeSpec,
        kwargs_spec: torch.utils._pytree.TreeSpec,
        output_unflatten_spec: torch.utils._pytree.TreeSpec,
        static_input_surface: tuple[Tensor, ...],
        static_outputs: tuple[Tensor | None, ...],
        static_grad_outputs: tuple[Tensor | None, ...],
        static_grad_inputs: tuple[Tensor | None, ...],
        returned_param_grad_clone_slots: tuple[bool, ...],
    ) -> Callable[..., object]:
        class Graphed(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx: object,
                skip_quantized_param_update: bool | None,
                cuda_graph_stream: torch.cuda.Stream,
                cuda_graph_event: torch.cuda.Event | None,
                *inputs: Tensor,
            ) -> tuple[Tensor | None, ...]:
                ctx.cuda_graph_stream = cuda_graph_stream
                ctx.cuda_graph_event = cuda_graph_event
                ctx.is_first_quantized_module = False
                if quantization_manager is not None:
                    ctx.is_first_quantized_module = (
                        quantization_manager.is_first_fp8_module()
                    )
                    if (
                        ctx.is_first_quantized_module
                        and skip_quantized_param_update is not None
                    ):
                        quantization_manager.quantization_state.skip_fp8_weight_update_tensor.fill_(
                            skip_quantized_param_update
                        )
                # At this stage, only user-input leaves may be new tensors.
                for i in range(len_user_args):
                    if static_input_surface[i].data_ptr() != inputs[i].data_ptr():
                        static_input_surface[i].copy_(inputs[i])
                caller_stream = torch.cuda.current_stream()
                if cuda_graph_stream != caller_stream:
                    cuda_graph_stream.wait_stream(caller_stream)
                    with torch.cuda.stream(cuda_graph_stream):
                        fwd_graph.replay()
                    if cuda_graph_event is not None:
                        caller_stream.wait_event(cuda_graph_event)
                    else:
                        caller_stream.wait_stream(cuda_graph_stream)
                else:
                    fwd_graph.replay()
                if not isinstance(static_outputs, tuple):
                    raise AssertionError(
                        f"static_outputs must be tuple, got {type(static_outputs)}"
                    )
                return tuple(
                    o.detach() if o is not None else None for o in static_outputs
                )

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(
                ctx: object, *grads: Tensor | None
            ) -> tuple[Tensor | None, ...]:
                if not is_training:
                    raise RuntimeError(
                        "This callable was graphed in inference mode"
                        " (all callables were in eval mode); its graphed"
                        " backward is not supported."
                    )
                if len(grads) != len(static_grad_outputs):
                    raise AssertionError(
                        f"len(grads)={len(grads)} != len(static_grad_outputs)={len(static_grad_outputs)}"
                    )
                for g, grad in zip(static_grad_outputs, grads):
                    if g is not None:
                        # don't copy if autograd gods have been kind and the
                        # incoming grad is already in the right place
                        if g.data_ptr() != grad.data_ptr():
                            g.copy_(grad)
                caller_stream = torch.cuda.current_stream()
                if ctx.cuda_graph_stream != caller_stream:
                    ctx.cuda_graph_stream.wait_stream(caller_stream)
                    with torch.cuda.stream(ctx.cuda_graph_stream):
                        bwd_graph.replay()
                    if ctx.cuda_graph_event is not None:
                        caller_stream.wait_event(ctx.cuda_graph_event)
                    else:
                        caller_stream.wait_stream(ctx.cuda_graph_stream)
                else:
                    bwd_graph.replay()

                if ctx.is_first_quantized_module:
                    quantization_manager.reduce_and_update_fp8_tensors(
                        forward=False
                    )

                # Input args that didn't require grad expect a None gradient.
                if not isinstance(static_grad_inputs, tuple):
                    raise AssertionError(
                        f"static_grad_inputs must be tuple, got {type(static_grad_inputs)}"
                    )
                grad_inputs = []
                for index, grad_input in enumerate(static_grad_inputs):
                    if grad_input is None:
                        grad_inputs.append(None)
                    elif returned_param_grad_clone_slots[index]:
                        grad_inputs.append(grad_input.detach().clone())
                    else:
                        grad_inputs.append(grad_input.detach())
                return (None, None, None) + tuple(grad_inputs)

        def functionalized(*user_args: object, **user_kwargs: object) -> object:
            # Runs the autograd function with inputs == all inputs to the graph that might require grad
            # (positional leaves + sampled-keyword leaves + module parameters)
            # Assumes module params didn't change since capture.
            cuda_graph_stream = user_kwargs.pop(
                "cuda_graph_stream", torch.cuda.current_stream()
            )
            cuda_graph_event = user_kwargs.pop("cuda_graph_event", None)
            skip_quantized_param_update = None
            if cache_quantized_params:
                if "is_first_microbatch" not in user_kwargs or not isinstance(
                    user_kwargs["is_first_microbatch"], bool
                ):
                    raise ValueError(
                        "`is_first_microbatch` boolean kwarg must be provided "
                        "for quantized weight caching."
                    )
                skip_quantized_param_update = not user_kwargs.pop(
                    "is_first_microbatch"
                )
            if not kwargs_keys and user_kwargs:
                raise TypeError(
                    "got unexpected keyword arguments"
                    f" {sorted(user_kwargs)}; this callable was graphed without"
                    " sample_kwargs"
                )
            for key in kwargs_keys:
                if key not in user_kwargs:
                    raise TypeError(
                        f"Keyword argument '{key}' was in sample_kwargs at capture"
                        " time but was not provided at replay."
                    )

            flatten_user_args, replay_args_spec = torch.utils._pytree.tree_flatten(
                user_args
            )
            flatten_user_kwargs, replay_kwargs_spec = (
                torch.utils._pytree.tree_flatten(
                    [user_kwargs[key] for key in kwargs_keys]
                )
            )
            if replay_args_spec != args_spec:
                raise ValueError(
                    "Replay positional argument structure does not match sample_args."
                )
            if replay_kwargs_spec != kwargs_spec:
                raise ValueError(
                    "Replay keyword argument structure does not match sample_kwargs."
                )
            flatten_user_args.extend(flatten_user_kwargs)
            if not all(
                isinstance(user_input, torch.Tensor)
                for user_input in flatten_user_args
            ):
                raise TypeError("Every replay input leaf must be a Tensor.")
            if len(flatten_user_args) != len_user_args:
                raise ValueError(
                    f"Replay got {len(flatten_user_args)} input tensors but the"
                    f" graph was captured with {len_user_args}."
                )
            out = Graphed.apply(
                skip_quantized_param_update,
                cuda_graph_stream,
                cuda_graph_event,
                *(tuple(flatten_user_args) + module_params),
            )
            return torch.utils._pytree.tree_unflatten(out, output_unflatten_spec)

        return functionalized

    # With an explicit order, return one function per invocation and leave
    # original module forwards untouched. The no-order compatibility path
    # continues to swap module forwards in place.
    ret: list[_ModuleOrCallable] = []
    for i, func in enumerate(graph_callables):
        if func is None:
            raise AssertionError(f"No callable was captured for invocation {i}.")
        graphed = make_graphed_autograd_function(
            fwd_graphs[i],
            bwd_graphs[i],
            per_callable_module_params[i],
            per_callable_len_user_args[i],
            per_callable_kwargs_keys[i],
            per_callable_args_specs[i],
            per_callable_kwargs_specs[i],
            per_callable_output_unflatten_spec[i],
            per_callable_static_input_surfaces[i],
            per_callable_static_outputs[i],
            per_callable_static_grad_outputs[i],
            per_callable_static_grad_inputs[i],
            per_callable_clone_slots[i]
            if per_callable_clone_slots[i] is not None
            else _returned_param_grad_clone_slots(
                per_callable_static_grad_inputs[i],
                per_callable_module_params[i],
            ),
        )

        if isinstance(func, torch.nn.Module):

            def make_graphed_forward(
                func: torch.nn.Module,
                graph_training_state: bool,
                graphed: Callable[..., _R],
                orig_fwd: Callable[..., _R],
                te_state_modules: set[torch.nn.Module],
            ) -> Callable[..., _R]:
                def new_fwd(*user_args: object, **user_kwargs: object) -> _R:
                    # If the module's training-or-eval state matches what we graphed,
                    # run the graph, otherwise run the original forward method
                    if func.training == graph_training_state:
                        _prepare_te_state_for_replay(
                            te_state_modules, _te_graph_runtime
                        )
                        return graphed(*user_args, **user_kwargs)
                    else:
                        return orig_fwd(*user_args, **user_kwargs)

                return new_fwd

            forward = make_graphed_forward(
                func,
                func.training,
                graphed,
                func.forward,
                visited_te_state_modules.get(i, set()),
            )
            if order_was_none:
                func.forward = forward
                ret.append(func)
            else:
                ret.append(forward)
        else:
            ret.append(graphed)

        def make_attribute_functions(
            graph_idx: int,
        ) -> tuple[Callable[[], None], Callable[[], None]]:
            """Bind delayed-wgrad replay and lifetime control to one invocation."""

            def backward_dw() -> None:
                """Replay this invocation's delayed weight-gradient graph."""
                if not need_bwd_dw_graph.get(graph_idx, False):
                    return
                bwd_dw_graphs[graph_idx].replay()

                # A CUDA graph does not replay Python-side parameter-gradient
                # accumulation/reduction hooks. TE #2614 explicitly retriggers
                # them after wgrad replay; duck typing preserves that behavior
                # for both direct TE-like modules and fused BasicOperations.
                for module in visited_dw_modules.get(graph_idx, set()):
                    trigger = getattr(
                        module,
                        "_trigger_wgrad_accumulation_and_reduce_hooks",
                        None,
                    )
                    if trigger is not None and module.need_backward_dw():
                        trigger()

            def reset() -> None:
                """Release this invocation's captured CUDA graphs."""
                fwd_graphs[graph_idx].reset()
                bwd_graphs[graph_idx].reset()
                bwd_dw_graphs[graph_idx].reset()

            return backward_dw, reset

        backward_dw_func, reset_func = make_attribute_functions(i)
        setattr(ret[-1], "backward_dw", backward_dw_func)
        setattr(ret[-1], "reset", reset_func)

    if just_one_callable:
        return ret[0]

    return tuple(ret)


def make_graphed_callables(
    callables: _ModuleOrCallable | tuple[_ModuleOrCallable, ...],
    sample_args: tuple[Tensor, ...] | tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    sample_kwargs: dict[str, object] | tuple[dict[str, object], ...] | None = None,
    clone_param_grads_on_return: bool = True,
    retain_graph_in_backward: bool = False,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
    enabled: bool | tuple[bool, ...] | None = None,
    calibrating: bool | None = None,
    recipe: object | None = None,
    amax_reduction_group: object | None = None,
    cache_quantized_params: bool | None = None,
    _order: list[int | float] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    _reuse_graph_input_output_buffers: bool = False,
) -> _ModuleOrCallable | tuple[_ModuleOrCallable, ...]:
    r"""Accept callables (functions or :class:`nn.Module<torch.nn.Module>`\ s) and returns graphed versions.

    Drop-in superset of :func:`torch.cuda.make_graphed_callables` (PyTorch
    v2.11.0 semantics). Enhancements are additive keyword arguments; a
    torch-native call sees identical behavior, except that callables that are
    all in inference mode are captured forward-only, mixed training and
    inference tuples are rejected, and unused module parameters discovered by
    warmup are removed instead of treated as unused user inputs. Capture-time backward uses
    ``torch.autograd.backward`` and reads ``input.grad`` so activation
    recomputation works inside a graphed callable. Accordingly, every
    requires-grad sample input must be a leaf tensor or have ``retain_grad()``
    enabled. Requires-grad tensors captured only by a closure are outside the
    isolated static input surface and are unsupported.

    Each graphed callable's forward pass runs its source callable's
    forward CUDA work as a CUDA graph inside a single autograd node.

    The graphed callable's forward pass also appends
    a backward node to the autograd graph. During backward, this node runs the
    callable's backward work as a CUDA graph.

    Therefore, each graphed callable should be a drop-in replacement for its source callable
    in an autograd-enabled training loop.

    Arguments:
        callables (torch.nn.Module or Python function, or tuple of these): Callable or callables to graph.
            If you pass a tuple of callables, their order in the tuple must be the same order
            they'll run in the live workload.
        sample_args (tuple of Tensors, or tuple of tuples of Tensors): Samples args for each callable.
            If a single callable was passed, ``sample_args`` must be a single tuple of argument Tensors.
            If a tuple of callables was passed, ``sample_args`` must be a tuple of equally many
            tuples of argument Tensors.
        num_warmup_iters (int): The number of warmup iterations. Each iteration follows the
            complete ordered forward/backward schedule, including delayed-wgrad half-steps.
            Zero is supported when callers have already completed any required lazy initialization
            outside this helper, except that delayed-weight-gradient protocol modules and
            ``backward_dw`` half-step schedules require at least one warmup iteration. Currently,
            ``DataDistributedParallel`` needs 11 iterations for warm up. Default: ``3``.
        allow_unused_input (bool): If False, specifying inputs that were not used when computing outputs
            (and therefore their grad is always zero) is an error. Defaults to False.
        pool (optional): Token (returned by :func:`torch.cuda.graph_pool_handle` or
            :meth:`other_Graph_instance.pool()<torch.cuda.CUDAGraph.pool>`) that hints this graph may share memory
            with the indicated pool.
        sample_kwargs (dict, or tuple of dicts, optional): Sample keyword-input pytrees for
            each callable. Their Tensor leaves join the static input surface in capture-time
            key order. Replay must provide the same keys and the same positional and keyword
            pytree structures; top-level keyword order is irrelevant and extra keys are ignored.
        clone_param_grads_on_return (bool): Clone parameter gradients before returning them
            from graphed backward. This prevents ``param.grad`` and retained hook tensors from
            aliasing static CUDA-graph buffers that a later replay can overwrite. Parameters
            with a true ``skip_backward_post_hook`` attribute opt out. Setting this to ``False``
            restores native aliasing and requires callers to consume gradients before replay.
            Default: ``True``.
        retain_graph_in_backward (bool): Preserve the capture-time autograd graph after
            backward capture. This is needed when a later capture-time operation reuses
            that graph. It does not enable higher-order differentiation through replayed
            graphed callables. Default: ``False``.
        pre_warmup_hook (callable, optional): Called with no arguments once before the
            complete warmup phase, inside the warmup side-stream context.
        post_warmup_hook (callable, optional): Called with no arguments once after the
            complete warmup phase, inside the warmup side-stream context.
        capture_time_hooks (list of dict or None, optional): One entry per original
            callable. Each dict may contain ``forward_pre_hooks``, ``forward_hooks``,
            ``backward_pre_hooks``, and ``backward_hooks`` maps. Every hook receives only
            its original callable and must return ``None``. Hooks run around both warmup
            and graph capture, outside the CUDA graph context, and are never replayed.
        enabled (bool or tuple of bool, optional): Enable TE low-precision
            quantization for each original callable. A tuple must have one entry per
            callable. When any entry is true and ``recipe`` is omitted, TE v2.16's
            default FP8 recipe is used. Default: ``False``.
        calibrating (bool, optional): Collect quantization statistics while low-precision
            execution is disabled. Default: ``False``.
        recipe (TE Recipe, optional): Low-precision recipe passed to TE's released
            quantization autocast.
        amax_reduction_group (ProcessGroup, optional): Group over which TE reduces amax
            values at the end of a training step.
        cache_quantized_params (bool, optional): Cache quantized weights across
            microbatches. Replay must then provide the reserved boolean keyword
            ``is_first_microbatch`` so TE can update cached weights only on the first
            microbatch. Default: ``False``.
        _order (list of int or float, optional): Interleaved-pipeline capture schedule.
            A positive chunk id schedules that chunk's forward layers; its negative id
            schedules the same layers' backward graphs in reverse. Each chunk must appear
            the same number of times in both directions. With ``_order``, ``callables`` is
            the concatenation of all chunk layers and ``sample_args`` has one entry per
            ``(chunk, microbatch, layer)`` invocation in chunk-major order. The result is
            one graphed callable per invocation, and module ``forward`` methods are not
            replaced in place. B1 delayed weight-gradient graphs use a negative half-step
            after the corresponding backward (for example, ``-1.5`` after ``-1``) and
            before that chunk's next backward. Half-step schedules require one layer per
            chunk and an explicit ``_num_layers_per_chunk``.
        _num_layers_per_chunk (int or list of int, optional): Number of callable layers
            in each model chunk. A single integer applies to every chunk. If omitted,
            layers are derived as an equal split from ``sample_args`` and ``_order``.
        _reuse_graph_input_output_buffers (bool): Reuse compatible static input
            buffers after their scheduled backward has consumed them, deduplicate
            grad-output buffers by signature, and weak-reference graph-owned outputs
            and grad inputs once their capture-time lifetimes end. This requires an
            explicit ``_order`` and training mode, and replay must follow the captured
            schedule so aliased buffers are consumed before reuse. Default: ``False``.

    Replay-time keyword arguments:
        is_first_microbatch (bool): Required when ``cache_quantized_params=True``.
            ``True`` updates cached quantized weights; ``False`` reuses them. This is a
            replay-control keyword and is not passed through the captured callable.
        cuda_graph_stream (torch.cuda.Stream, optional): Replay both forward and
            backward graphs on this stream. The replay stream first waits for the
            caller stream. If omitted, replay uses the current caller stream.
        cuda_graph_event (torch.cuda.Event, optional): A user-managed external event
            (created with ``torch.cuda.Event(external=True)``) recorded by work inside
            the captured graph. With a non-current replay stream, the caller stream
            waits this event after replay is enqueued instead of waiting for the entire
            replay stream. If omitted, the caller waits the full stream.

    Returned callable methods:
        backward_dw(): Replay this invocation's separately captured delayed
            weight-gradient graph, then run its Python-side accumulation and reduction
            hooks. This is a no-op when no visited module exposes the import-free
            ``need_backward_dw()`` / ``backward_dw()`` protocol.
        reset(): Release this invocation's captured forward and backward CUDA
            graphs, including its delayed weight-gradient graph. Replay through that
            wrapper then raises because its graphs no longer exist. Plain callables and
            explicit-``_order`` wrappers can be captured again from their original
            callable. A module captured without ``_order`` cannot be recaptured in place
            after reset because its ``forward`` remains replaced by the retired graph
            wrapper; use a fresh module instead.

    .. note::
        The ``requires_grad`` state of each Tensor leaf in ``sample_args`` and
        ``sample_kwargs`` must match the state expected for the corresponding real input.

    .. warning::
        Every leaf in ``sample_args`` and ``sample_kwargs`` must be a Tensor. Other leaf
        types are not allowed.

    .. warning::
        Returned callables do not support higher order differentiation (e.g., double backward).

    .. warning::
        In any :class:`~torch.nn.Module` passed to :func:`~make_graphed_callables`, only parameters
        may be trainable. Buffers must have ``requires_grad=False``.

    .. warning::
        After you pass a :class:`torch.nn.Module` through :func:`~make_graphed_callables`,
        you may not add or remove any of that Module's parameters or buffers.

    .. warning::
        :class:`torch.nn.Module`\s passed to :func:`~make_graphed_callables` must not have module hooks
        registered on them at the time they are passed. However, registering hooks on modules *after* passing them
        through :func:`~make_graphed_callables` is allowed.

    .. warning::
        When running a graphed callable, positional and sampled-keyword inputs must have the
        same pytree structures they had in ``sample_args`` and ``sample_kwargs``.

    .. warning::
        The automatic mixed precision is supported in :func:`~make_graphed_callables` only with disabled
        caching. The context manager `torch.cuda.amp.autocast()` must have `cache_enabled=False`.

    .. note::
        All module callables must be in the same training state. If they are all in evaluation
        mode, only their forward graphs are captured and calling backward on a graphed result
        raises an inference-mode error. A plain Python callable counts as training.

    .. note::
        With at least one warmup iteration, the first complete schedule determines which
        module parameters receive gradients; later warmup schedules must produce the same
        parameter set. Unused parameters are removed from the graphed autograd input surface.
        With zero warmup iterations that participation cannot be discovered, so unused-parameter
        hooks may observe the inherited custom-autograd ``None`` gradient behavior.

    .. warning::
        Static buffer reuse inherits TE v2.16's non-owning CUDA-array-interface contract:
        reuse signatures do not include stride or ``requires_grad``, and weak-reference
        reconstruction supports only the documented TE dtype set and contiguous storage.

    .. note::
        Quantization arguments are optional TE-only controls. Omitting all of them does
        not by itself import TransformerEngine. If the application has already loaded TE,
        the following RNG integration still applies.

    .. note::
        When compatible TE v2.16 is already loaded by the application, or quantization
        activates the optional TE path, capture preserves the default CUDA generator and
        every active TE graph-safe RNG tracker state. Named tracker generators are
        registered with the forward, backward, and delayed-wgrad graphs. If graph-safe
        tracker APIs are unavailable, capture preserves and restores the
        ordinary torch CUDA RNG state instead. A core-only call does not import TE to
        discover tracker state.

    .. note::
        The optional TE v2.16 path preserves TE/FP8 module state around capture:
        DelayedScaling scale, amax-history, recipe, and reduction-group metadata for
        TE base modules and fused BasicOperations. At replay it refreshes the active
        recipe/group and global amax-buffer registration only for TE submodules that
        actually participated in that invocation's forward pass.
    """
    original_callables = callables if isinstance(callables, tuple) else (callables,)
    quantization_options = _canonicalize_quantization_options(
        len(original_callables),
        enabled=enabled,
        calibrating=calibrating,
        recipe=recipe,
        amax_reduction_group=amax_reduction_group,
        cache_quantized_params=cache_quantized_params,
    )

    quantization = None
    recipe = quantization_options.recipe
    old_call_funcs: dict[type, Callable[..., object]] = {}
    te_graph_runtime = None
    saved_fp8_tensors: list[_FP8ModuleState] | None = None
    rng_runtime = None
    graph_safe_rng = False
    rng_generators: tuple[torch.Generator, ...] = ()
    registered_generator_states: tuple[torch.Generator, ...] = ()
    original_rng_states: tuple[Tensor, ...] | Tensor | None = None
    try:
        from ._te import compatible_te_is_loaded

        te_runtime_loaded = compatible_te_is_loaded()
        if quantization_options.requested:
            from ._te import require_te_quantization

            quantization = require_te_quantization("quantized graph capture")
            if any(quantization_options.enabled) and recipe is None:
                recipe = quantization.get_default_fp8_recipe()
            elif not any(quantization_options.enabled):
                recipe = None

            module_uses_quantization = dict(
                zip(
                    (id(module) for module in original_callables),
                    quantization_options.enabled,
                )
            )
            for module in original_callables:
                if not isinstance(module, torch.nn.Module):
                    raise TypeError(f"Graphing for {type(module)} is not supported.")
                module_cls = type(module)
                if module_cls in old_call_funcs:
                    continue
                old_call_funcs[module_cls] = module_cls.__call__

                def quantized_call(
                    self: torch.nn.Module,
                    *args: object,
                    _module_cls: type = module_cls,
                    **kwargs: object,
                ) -> object:
                    with quantization.autocast(
                        enabled=module_uses_quantization.get(id(self), False),
                        calibrating=quantization_options.calibrating,
                        recipe=recipe,
                        amax_reduction_group=quantization_options.amax_reduction_group,
                        _graph=True,
                    ):
                        return old_call_funcs[_module_cls](self, *args, **kwargs)

                module_cls.__call__ = quantized_call

        if quantization_options.requested or te_runtime_loaded:
            from ._te import require_te_graph, require_te_rng

            te_graph_runtime = require_te_graph("TE/FP8 module-state capture")
            saved_fp8_tensors = save_fp8_tensors(
                original_callables,
                recipe,
                te_graph_runtime,
            )
            rng_runtime = require_te_rng("TE graph-safe RNG capture")
            graph_safe_rng = rng_runtime.graph_safe_rng_available()
            if graph_safe_rng:
                rng_generators = (
                    torch.cuda.default_generators[torch.cuda.current_device()],
                    *rng_runtime.get_all_rng_states().values(),
                )
                registered_generator_states = rng_generators[1:]
                original_rng_states = tuple(
                    generator.get_state() for generator in rng_generators
                )
            else:
                original_rng_states = torch.cuda.get_rng_state()

        return _make_graphed_callables(
            callables,
            sample_args,
            num_warmup_iters=num_warmup_iters,
            allow_unused_input=allow_unused_input,
            pool=pool,
            sample_kwargs=sample_kwargs,
            clone_param_grads_on_return=clone_param_grads_on_return,
            retain_graph_in_backward=retain_graph_in_backward,
            pre_warmup_hook=pre_warmup_hook,
            post_warmup_hook=post_warmup_hook,
            capture_time_hooks=capture_time_hooks,
            cache_quantized_params=quantization_options.cache_quantized_params,
            _quantization=quantization,
            _te_graph_runtime=te_graph_runtime,
            _extra_generator_states=registered_generator_states,
            _order=_order,
            _num_layers_per_chunk=_num_layers_per_chunk,
            _reuse_graph_input_output_buffers=_reuse_graph_input_output_buffers,
        )
    finally:
        try:
            if original_rng_states is not None:
                if graph_safe_rng:
                    if not isinstance(original_rng_states, tuple):
                        raise AssertionError(
                            "Graph-safe RNG capture must save one state per generator."
                        )
                    for generator, state in zip(
                        rng_generators, original_rng_states
                    ):
                        generator.set_state(state)
                else:
                    if isinstance(original_rng_states, tuple):
                        raise AssertionError(
                            "Fallback RNG capture must save one torch CUDA state."
                        )
                    torch.cuda.set_rng_state(original_rng_states)
        finally:
            try:
                for module_cls, old_call in old_call_funcs.items():
                    module_cls.__call__ = old_call
            finally:
                restore_fp8_tensors(
                    original_callables,
                    saved_fp8_tensors,
                    te_graph_runtime,
                )
