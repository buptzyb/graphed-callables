# Derived from PyTorch v2.13.0 torch/cuda/graphs.py (BSD-3-Clause; see
# THIRD_PARTY_LICENSES/LICENSE.pytorch and PROVENANCE.md). The complete
# byte-pinned upstream reference lives in _upstream/. This standalone
# adaptation uses only public torch.cuda objects.
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
from __future__ import annotations

import contextlib
import gc
import typing
from collections.abc import Callable, Sequence
from typing import overload, TYPE_CHECKING, TypeAlias, Union
from typing_extensions import ParamSpec, TypeVar

import torch
from torch import Tensor

from ._buffers import _grad_output_signature, _sample_signature, make_weak_ref
from ._hooks import _canonicalize_capture_time_hooks, _CaptureTimeHooks
from ._rng import (
    _canonicalize_extra_generators,
    _GeneratorStateGuard,
    _register_extra_generators,
)

if TYPE_CHECKING:
    from torch.cuda import _POOL_HANDLE

__all__ = [
    "is_graph_capturing",
    "make_graphed_callables",
    "set_capture_end",
    "set_capture_start",
]


_IS_GRAPH_CAPTURING = False


def set_capture_start() -> None:
    """Record the beginning of graphed-callable capture."""
    global _IS_GRAPH_CAPTURING
    _IS_GRAPH_CAPTURING = True


def set_capture_end() -> None:
    """Record the end of graphed-callable capture."""
    global _IS_GRAPH_CAPTURING
    _IS_GRAPH_CAPTURING = False


def is_graph_capturing() -> bool:
    """Return whether graphed callables are currently being captured."""
    return _IS_GRAPH_CAPTURING


def graph_pool_handle() -> _POOL_HANDLE:
    """Return a public PyTorch CUDA graph-pool token."""
    return torch.cuda.graph_pool_handle()


@contextlib.contextmanager
def _none_grad_context_wrapper(inputs: tuple[Tensor, ...]):
    """Clear input gradients temporarily and restore them on every exit.

    Backward-based harvesting reads ``input.grad``. Clearing these slots
    isolates capture from caller-owned accumulation, and the ``finally``
    restores the exact original objects after success or failure.
    """
    original_input_grads = tuple(input_tensor.grad for input_tensor in inputs)
    for input_tensor in inputs:
        input_tensor.grad = None
    try:
        yield
    finally:
        for input_tensor, original_grad in zip(inputs, original_input_grads):
            input_tensor.grad = original_grad


@contextlib.contextmanager
def _graph_context_wrapper(*args: object, **kwargs: object):
    """Disable automatic cyclic GC while a CUDA graph capture is active.

    Destroying an unreachable graph from cyclic GC during another capture can
    invalidate the active capture. Preserve the caller's original GC state even
    when entering, running, or leaving the graph context raises.
    """
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        with torch.cuda.graph(*args, **kwargs):
            yield
    finally:
        if gc_was_enabled:
            gc.enable()


_R = TypeVar("_R")
_P = ParamSpec("_P")

_ModuleOrCallable: TypeAlias = Union["torch.nn.Module", Callable[..., object]]


def _make_graphed_callables(
    callables: _ModuleOrCallable | tuple[_ModuleOrCallable, ...],
    sample_args: tuple[Tensor, ...] | tuple[tuple[Tensor, ...], ...],
    *,
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    sample_kwargs: dict[str, object] | tuple[dict[str, object], ...] | None = None,
    _order: list[int] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    retain_graph_in_backward: bool = False,
    _reuse_graph_input_output_buffers: bool = False,
    clone_param_grads_on_return: bool = True,
    _rng_guard: _GeneratorStateGuard,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
) -> _ModuleOrCallable | tuple[_ModuleOrCallable, ...]:
    """Internal implementation for :func:`make_graphed_callables`."""
    if torch.is_autocast_enabled() and torch.is_autocast_cache_enabled():
        raise RuntimeError(
            "make_graphed_callables does not support the autocast caching. Please set `cache_enabled=False`."
        )

    just_one_callable = False

    _sample_args: tuple[tuple[Tensor, ...], ...]
    if not isinstance(callables, tuple):
        just_one_callable = True
        callables = (callables,)
        _sample_args = (typing.cast(tuple[Tensor, ...], sample_args),)
    else:
        _sample_args = typing.cast(tuple[tuple[Tensor, ...], ...], sample_args)

    # Preserve PyTorch's plain-callable contract while adopting TE's
    # all-training or all-inference module boundary.
    per_callable_training = [getattr(c, "training", True) for c in callables]
    is_training = all(per_callable_training)
    if not is_training and any(per_callable_training):
        raise RuntimeError(
            "make_graphed_callables only supports callables that are all in "
            "training or all in inference mode."
        )

    # Canonicalize both public modes onto TE's ordered layout. A torch-style
    # call becomes one chunk and one microbatch; explicit schedules use the
    # same warmup and capture loops with chunk-major invocation samples.
    order_was_none = _order is None
    if order_was_none:
        if len(_sample_args) != len(callables):
            raise ValueError(
                "Expected sample_args to have the same length as callables, "
                f"but got {len(_sample_args)} sample_args for {len(callables)} callables"
            )
        num_model_chunks = 1
        num_microbatches = 1
        canonical_num_layers_per_chunk = [len(callables)]
        canonical_order = [1, -1]
    else:
        if just_one_callable:
            raise ValueError(
                "_order requires a tuple of callables with per-invocation sample_args."
            )
        if not isinstance(_order, list):
            raise TypeError("_order must be a list of non-zero integers.")
        if not _order:
            raise ValueError("_order must not be empty.")
        if not all(
            isinstance(chunk_id, int) and not isinstance(chunk_id, bool)
            for chunk_id in _order
        ):
            raise ValueError("_order must contain only non-zero integers.")
        if any(chunk_id == 0 for chunk_id in _order):
            raise ValueError("_order entries must be non-zero.")

        positive_chunk_ids = [chunk_id for chunk_id in _order if chunk_id > 0]
        if not positive_chunk_ids:
            raise ValueError("_order must contain at least one forward chunk id.")
        num_model_chunks = max(positive_chunk_ids)
        if any(abs(chunk_id) > num_model_chunks for chunk_id in _order):
            raise ValueError(
                f"Invalid _order {_order}: chunk ids must be within "
                f"[-{num_model_chunks}, {num_model_chunks}]."
            )
        num_microbatches = len(_order) // num_model_chunks // 2
        expected_order_length = num_model_chunks * num_microbatches * 2
        if num_microbatches == 0 or expected_order_length != len(_order):
            raise ValueError(
                "Invalid _order: expected num_model_chunks "
                f"({num_model_chunks}) * num_microbatches ({num_microbatches}) "
                f"* 2 == len(_order) ({len(_order)})."
            )
        for chunk_id in range(1, num_model_chunks + 1):
            forward_count = _order.count(chunk_id)
            backward_count = _order.count(-chunk_id)
            if (
                forward_count != num_microbatches
                or backward_count != num_microbatches
            ):
                raise ValueError(
                    f"Invalid _order: chunk {chunk_id} must appear exactly "
                    f"{num_microbatches} times forward ({forward_count}) and "
                    f"backward ({backward_count})."
                )

        if _num_layers_per_chunk is None:
            invocation_groups = num_model_chunks * num_microbatches
            if (
                len(_sample_args) < invocation_groups
                or len(_sample_args) % invocation_groups != 0
            ):
                raise ValueError(
                    "Cannot derive layers per chunk: len(sample_args) must be "
                    f"a positive multiple of {invocation_groups}; got "
                    f"{len(_sample_args)}. Pass _num_layers_per_chunk for "
                    "uneven chunks."
                )
            num_layers = len(_sample_args) // invocation_groups
            canonical_num_layers_per_chunk = [num_layers] * num_model_chunks
        elif isinstance(_num_layers_per_chunk, int) and not isinstance(
            _num_layers_per_chunk, bool
        ):
            if _num_layers_per_chunk <= 0:
                raise ValueError("_num_layers_per_chunk entries must be positive.")
            canonical_num_layers_per_chunk = [
                _num_layers_per_chunk
            ] * num_model_chunks
        else:
            if not isinstance(_num_layers_per_chunk, list):
                raise TypeError(
                    "_num_layers_per_chunk must be an int, a list of ints, or None."
                )
            if len(_num_layers_per_chunk) != num_model_chunks:
                raise ValueError(
                    "If _num_layers_per_chunk is provided, it must be an "
                    f"integer or a list of {num_model_chunks} integers, but "
                    f"got {_num_layers_per_chunk}."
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
            canonical_num_layers_per_chunk = list(_num_layers_per_chunk)

        total_num_layers = sum(canonical_num_layers_per_chunk)
        if len(callables) != total_num_layers:
            raise ValueError(
                f"Callables should have {total_num_layers} entries when "
                f"_order is provided, but got {len(callables)}."
            )
        expected_sample_args = total_num_layers * num_microbatches
        if len(_sample_args) != expected_sample_args:
            raise ValueError(
                f"Expected {expected_sample_args} sample_args for _order, "
                f"but got {len(_sample_args)}."
            )
        canonical_order = list(_order)

    _prefix_num_layers = [0]
    for num_layers in canonical_num_layers_per_chunk:
        _prefix_num_layers.append(_prefix_num_layers[-1] + num_layers)

    # Preserve capture-time top-level key order so replay is independent of
    # the caller's keyword ordering while retaining each value's pytree shape.
    _sample_kwargs: tuple[dict[str, object], ...]
    if sample_kwargs is None:
        _sample_kwargs = tuple({} for _ in _sample_args)
    elif just_one_callable:
        if not isinstance(sample_kwargs, dict):
            raise TypeError(
                "With a single callable, sample_kwargs must be a dict, got "
                f"{type(sample_kwargs).__name__}."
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
                f"but got {len(_sample_kwargs)} sample_kwargs for "
                f"{len(callables)} callables"
            )
        raise ValueError(
            "With _order, sample_kwargs and sample_args must have the same "
            f"length, but got {len(_sample_kwargs)} and {len(_sample_args)}."
        )
    if not all(isinstance(key, str) for kwargs in _sample_kwargs for key in kwargs):
        raise TypeError("sample_kwargs keys must all be strings.")
    replay_control_keys = {"cuda_graph_stream", "cuda_graph_event"}
    for invocation_idx, kwargs in enumerate(_sample_kwargs):
        conflicts = sorted(replay_control_keys.intersection(kwargs))
        if conflicts:
            raise ValueError(
                "sample_kwargs contains reserved replay-control keys for "
                f"invocation {invocation_idx}: {conflicts}. Pass them only "
                "when replaying the returned graphed callable."
            )

    # TE #1234: once a scheduled backward consumes one microbatch's
    # inputs, a later compatible forward may reuse those static buffers.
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

        sample_args_mut = list(_sample_args)
        sample_kwargs_mut = list(_sample_kwargs)
        forward_sample_queues: dict[
            int, list[tuple[tuple[object, ...], int]]
        ] = {}
        consumed_sample_queues: dict[tuple[object, ...], list[int]] = {}
        forward_indices = [0] * num_model_chunks
        for chunk_id in canonical_order:
            model_chunk = abs(chunk_id) - 1
            if chunk_id > 0:
                sample_start_idx = (
                    _prefix_num_layers[model_chunk] * num_microbatches
                    + forward_indices[model_chunk]
                    * canonical_num_layers_per_chunk[model_chunk]
                )
                forward_sample_indices = range(
                    sample_start_idx,
                    sample_start_idx
                    + canonical_num_layers_per_chunk[model_chunk],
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
                        sample_args_mut[invocation_idx] = sample_args_mut[reuse_idx]
                        sample_kwargs_mut[invocation_idx] = sample_kwargs_mut[
                            reuse_idx
                        ]
                forward_indices[model_chunk] += 1
            else:
                chunk_queue = forward_sample_queues.get(model_chunk, [])
                num_consumed = min(
                    len(chunk_queue),
                    canonical_num_layers_per_chunk[model_chunk],
                )
                for sample_key, invocation_idx in chunk_queue[:num_consumed]:
                    consumed_sample_queues.setdefault(sample_key, []).append(
                        invocation_idx
                    )
                forward_sample_queues[model_chunk] = chunk_queue[num_consumed:]

        _sample_args = tuple(sample_args_mut)
        _sample_kwargs = tuple(sample_kwargs_mut)

    per_callable_kwargs_keys = [list(kwargs) for kwargs in _sample_kwargs]

    for hook_name, hook in (
        ("pre_warmup_hook", pre_warmup_hook),
        ("post_warmup_hook", post_warmup_hook),
    ):
        if hook is not None and not callable(hook):
            raise TypeError(f"{hook_name} must be callable or None.")

    canonical_capture_time_hooks = _canonicalize_capture_time_hooks(
        len(callables), capture_time_hooks
    )

    def _run_capture_time_hooks(callable_idx: int, hook_name: str) -> None:
        """Run one simplified PR #2831 hook map outside graph capture."""
        for hook in canonical_capture_time_hooks[callable_idx][hook_name].values():
            if hook(callables[callable_idx]) is not None:
                raise RuntimeError(
                    f"capture_time_hooks {hook_name} must return None."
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
        _sample_args,
        _sample_kwargs,
        per_callable_kwargs_keys,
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

    # Backward-based harvesting reads ``input.grad``. Autograd populates it
    # only for leaves, or non-leaves whose callers explicitly retained it.
    for sample_inputs in flatten_sample_args:
        for sample_input in sample_inputs:
            if sample_input.requires_grad and not (
                sample_input.is_leaf or sample_input.retains_grad
            ):
                raise RuntimeError(
                    "Sample inputs that require grad must be leaf tensors or "
                    "have retain_grad() set because backward-based gradient "
                    "harvesting reads input.grad."
                )

    # These arrays are per invocation in chunk-major, microbatch, layer
    # layout, matching the indexing formula used by both schedule loops.
    per_callable_len_user_args = [len(args) for args in flatten_sample_args]
    per_callable_invocation_callables: list[_ModuleOrCallable] = []
    per_callable_unfiltered_module_params = []
    for m_chunk in range(num_model_chunks):
        for _ in range(num_microbatches):
            for l_no in range(canonical_num_layers_per_chunk[m_chunk]):
                callable_idx = _prefix_num_layers[m_chunk] + l_no
                invocation_callable = callables[callable_idx]
                per_callable_invocation_callables.append(invocation_callable)
                per_callable_unfiltered_module_params.append(
                    tuple(invocation_callable.parameters())
                    if isinstance(invocation_callable, torch.nn.Module)
                    else ()
                )
    per_callable_module_params = list(per_callable_unfiltered_module_params)
    per_callable_static_input_surfaces = [
        flatten_sample_args[i] + per_callable_module_params[i]
        for i in range(len(_sample_args))
    ]
    per_callable_warmup_param_sets: list[
        tuple[torch.nn.Parameter, ...] | None
    ] = [None] * len(_sample_args)

    def _partition_harvested_grads(
        func_idx: int,
        static_input_surface: tuple[Tensor, ...],
        grad_inputs: tuple[Tensor | None, ...],
    ) -> tuple[torch.nn.Parameter, ...]:
        """Validate user gradients and return module parameters with gradients."""
        used_module_params = []
        grad_idx = 0
        len_user_args = per_callable_len_user_args[func_idx]
        for input_idx, input_tensor in enumerate(static_input_surface):
            if not input_tensor.requires_grad:
                continue
            grad_input = grad_inputs[grad_idx]
            grad_idx += 1
            if input_idx < len_user_args:
                if grad_input is None and not allow_unused_input:
                    raise RuntimeError(
                        "The input tensor requires grad, but the grad is None "
                        "after backward pass. Set allow_unused_input=True if "
                        "this is the desired behavior."
                    )
            elif grad_input is not None:
                used_module_params.append(input_tensor)
        return typing.cast(tuple[torch.nn.Parameter, ...], tuple(used_module_params))

    def _filter_and_check_warmup_params(
        func_idx: int,
        used_module_params: tuple[torch.nn.Parameter, ...],
        warmup_iter: int,
    ) -> None:
        """Filter unused parameters once and reject later gradient-set drift."""
        expected = per_callable_warmup_param_sets[func_idx]
        if expected is None:
            per_callable_warmup_param_sets[func_idx] = used_module_params
            per_callable_module_params[func_idx] = used_module_params
            per_callable_static_input_surfaces[func_idx] = (
                flatten_sample_args[func_idx] + used_module_params
            )
            return
        if len(expected) != len(used_module_params) or any(
            current is not previous
            for current, previous in zip(used_module_params, expected)
        ):
            raise RuntimeError(
                "The set of module parameters receiving gradients changed "
                f"during warmup iteration {warmup_iter}."
            )

    fwd_graphs = [torch.cuda.CUDAGraph() for _ in _sample_args]
    bwd_graphs = [torch.cuda.CUDAGraph() for _ in _sample_args]

    def _returned_param_grad_clone_slots(
        static_grad_inputs: tuple[Tensor | None, ...],
        module_params: tuple[torch.nn.Parameter, ...],
    ) -> tuple[bool, ...]:
        """Identify returned parameter gradients needing lifetime-safe clones.

        TE PR #2937: AccumulateGrad may install a returned parameter gradient
        directly as ``param.grad``. Returning the static CUDA-graph buffer would
        let a later replay silently overwrite a gradient retained by the caller.
        """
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

    def _run_warmup_forward(
        func_idx: int,
        func: _ModuleOrCallable,
        callable_idx: int,
    ) -> list[Tensor | None]:
        """Run forward for one callable during warmup; return flattened outputs."""
        _run_capture_time_hooks(callable_idx, "forward_pre_hooks")
        outputs = func(
            *_sample_args[func_idx],
            **_sample_kwargs[func_idx],
        )
        _run_capture_time_hooks(callable_idx, "forward_hooks")
        return torch.utils._pytree.tree_leaves(outputs)

    def _run_warmup_backward(
        func_idx: int,
        func: _ModuleOrCallable,
        outputs: list[Tensor | None],
        warmup_iter: int,
        callable_idx: int,
    ) -> None:
        """Run backward for one callable during warmup."""
        static_input_surface = (
            flatten_sample_args[func_idx]
            + per_callable_unfiltered_module_params[func_idx]
        )
        inputs = tuple(
            input_tensor
            for input_tensor in static_input_surface
            if input_tensor.requires_grad
        )
        outputs_requiring_grad = tuple(
            output
            for output in outputs
            if output is not None and output.requires_grad
        )
        grad_outputs = tuple(
            torch.empty_like(output) for output in outputs_requiring_grad
        )

        _run_capture_time_hooks(callable_idx, "backward_pre_hooks")

        if outputs_requiring_grad:
            with _none_grad_context_wrapper(inputs):
                torch.autograd.backward(
                    outputs_requiring_grad,
                    grad_tensors=grad_outputs,
                )
                grad_inputs = tuple(input_tensor.grad for input_tensor in inputs)
            used_module_params = _partition_harvested_grads(
                func_idx, static_input_surface, grad_inputs
            )
            _filter_and_check_warmup_params(
                func_idx, used_module_params, warmup_iter
            )
            del grad_inputs

        del grad_outputs, inputs, outputs_requiring_grad
        _run_capture_time_hooks(callable_idx, "backward_hooks")

    registered_generators = _rng_guard.start()
    _register_extra_generators(
        registered_generators,
        fwd_graphs,
        bwd_graphs,
    )

    mempool = graph_pool_handle() if pool is None else pool

    # A torch-style call and a real pipeline schedule now enter the same
    # ordered backbone. There is deliberately no legacy no-order path.
    _order = canonical_order
    _num_layers_per_chunk = canonical_num_layers_per_chunk

    # Warmup
    # Hopefully prevents cudnn benchmarking and other lazy-initialization CUDA
    # work from ending up in any captures.
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        if pre_warmup_hook is not None:
            pre_warmup_hook()

        for warmup_iter in range(num_warmup_iters):
            fwd_idx = [0] * num_model_chunks
            bwd_idx = [0] * num_model_chunks
            per_fwd_outputs: dict[
                int, list[Tensor | None]
            ] = {}  # per_callable_fwd_idx -> outstanding flattened outputs
            for c_id in _order:
                if c_id > 0:
                    m_chunk = c_id - 1
                    for l_no in range(_num_layers_per_chunk[m_chunk]):
                        callable_idx = _prefix_num_layers[m_chunk] + l_no
                        per_callable_fwd_idx = (
                            _prefix_num_layers[m_chunk] * num_microbatches
                        ) + (
                            fwd_idx[m_chunk] * _num_layers_per_chunk[m_chunk]
                            + l_no
                        )
                        func = callables[callable_idx]
                        outputs = _run_warmup_forward(
                            per_callable_fwd_idx,
                            func,
                            callable_idx,
                        )
                        if is_training:
                            per_fwd_outputs[per_callable_fwd_idx] = outputs
                        else:
                            del outputs
                    fwd_idx[m_chunk] += 1
                else:
                    m_chunk = -c_id - 1
                    if is_training:
                        for l_no in reversed(
                            range(_num_layers_per_chunk[m_chunk])
                        ):
                            callable_idx = _prefix_num_layers[m_chunk] + l_no
                            per_callable_bwd_idx = (
                                _prefix_num_layers[m_chunk] * num_microbatches
                            ) + (
                                bwd_idx[m_chunk]
                                * _num_layers_per_chunk[m_chunk]
                                + l_no
                            )
                            if per_callable_bwd_idx not in per_fwd_outputs:
                                raise RuntimeError(
                                    "Warmup schedule reached backward before its "
                                    "forward invocation at index "
                                    f"{per_callable_bwd_idx}."
                                )
                            outputs = per_fwd_outputs.pop(per_callable_bwd_idx)
                            func = callables[callable_idx]
                            _run_warmup_backward(
                                per_callable_bwd_idx,
                                func,
                                outputs,
                                warmup_iter,
                                callable_idx,
                            )
                            del outputs
                        bwd_idx[m_chunk] += 1
            if per_fwd_outputs:
                raise RuntimeError(
                    "Warmup schedule did not run backward for forward invocation "
                    f"indices {sorted(per_fwd_outputs)}."
                )

        if post_warmup_hook is not None:
            post_warmup_hook()

    torch.cuda.synchronize()

    # All captures share a mempool. Traverse the canonical schedule once so
    # memory is allocated in the same forward/backward order used by replay.
    per_callable_static_outputs: list[tuple[Tensor | None, ...] | None] = [
        None
    ] * len(_sample_args)
    per_callable_output_unflatten_spec: list[
        torch.utils._pytree.TreeSpec | None
    ] = [None] * len(_sample_args)
    per_callable_static_grad_outputs: list[tuple[Tensor | None, ...] | None] = [
        None
    ] * len(_sample_args)
    per_callable_static_grad_inputs: list[tuple[Tensor | None, ...] | None] = [
        None
    ] * len(_sample_args)
    per_callable_returned_param_grad_clone_slots: list[
        tuple[bool, ...] | None
    ] = [None] * len(_sample_args)
    static_grad_outputs_by_signature: dict[
        tuple[tuple[object, ...], ...], tuple[Tensor | None, ...]
    ] = {}
    previous_chunk_last_callable_bwd_idx: int | None = None

    fwd_idx = [0] * num_model_chunks
    bwd_idx = [0] * num_model_chunks
    for c_id in _order:
        if c_id > 0:
            m_chunk = c_id - 1
            for l_no in range(_num_layers_per_chunk[m_chunk]):
                callable_idx = _prefix_num_layers[m_chunk] + l_no
                per_callable_fwd_idx = (
                    _prefix_num_layers[m_chunk] * num_microbatches
                ) + (
                    fwd_idx[m_chunk] * _num_layers_per_chunk[m_chunk] + l_no
                )
                func = callables[callable_idx]
                args = _sample_args[per_callable_fwd_idx]
                kwargs = _sample_kwargs[per_callable_fwd_idx]
                fwd_graph = fwd_graphs[per_callable_fwd_idx]
                _run_capture_time_hooks(callable_idx, "forward_pre_hooks")
                with _graph_context_wrapper(fwd_graph, pool=mempool):
                    outputs = func(*args, **kwargs)
                _run_capture_time_hooks(callable_idx, "forward_hooks")

                flatten_outputs, spec = torch.utils._pytree.tree_flatten(outputs)
                per_callable_static_outputs[per_callable_fwd_idx] = tuple(
                    flatten_outputs
                )
                per_callable_output_unflatten_spec[per_callable_fwd_idx] = spec
                del outputs, flatten_outputs
            fwd_idx[m_chunk] += 1
        else:
            m_chunk = -c_id - 1
            previous_per_callable_bwd_idx: int | None = None
            for l_no in reversed(range(_num_layers_per_chunk[m_chunk])):
                callable_idx = _prefix_num_layers[m_chunk] + l_no
                per_callable_bwd_idx = (
                    _prefix_num_layers[m_chunk] * num_microbatches
                ) + (
                    bwd_idx[m_chunk] * _num_layers_per_chunk[m_chunk] + l_no
                )
                static_input_surface = per_callable_static_input_surfaces[
                    per_callable_bwd_idx
                ]
                static_outputs = per_callable_static_outputs[per_callable_bwd_idx]
                if static_outputs is None:
                    raise RuntimeError(
                        "Capture schedule reached backward before its forward "
                        f"invocation at index {per_callable_bwd_idx}."
                    )
                bwd_graph = bwd_graphs[per_callable_bwd_idx]
                grad_output_signature = _grad_output_signature(static_outputs)
                if (
                    _reuse_graph_input_output_buffers
                    and grad_output_signature in static_grad_outputs_by_signature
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
                    output
                    for output in static_outputs
                    if output is not None and output.requires_grad
                )
                grad_inputs = None
                if is_training:
                    _run_capture_time_hooks(callable_idx, "backward_pre_hooks")
                    if outputs_grad:
                        inputs = tuple(
                            input_tensor
                            for input_tensor in static_input_surface
                            if input_tensor.requires_grad
                        )
                        with _none_grad_context_wrapper(inputs), _graph_context_wrapper(
                            bwd_graph, pool=mempool
                        ):
                            torch.autograd.backward(
                                outputs_grad,
                                grad_tensors=tuple(
                                    output
                                    for output in static_grad_outputs
                                    if output is not None
                                ),
                                retain_graph=retain_graph_in_backward,
                            )
                            grad_inputs = tuple(
                                input_tensor.grad for input_tensor in inputs
                            )
                        used_module_params = _partition_harvested_grads(
                            per_callable_bwd_idx, static_input_surface, grad_inputs
                        )
                        expected = per_callable_warmup_param_sets[
                            per_callable_bwd_idx
                        ]
                        if expected is not None and (
                            len(expected) != len(used_module_params)
                            or any(
                                current is not previous
                                for current, previous in zip(
                                    used_module_params, expected
                                )
                            )
                        ):
                            raise RuntimeError(
                                "The set of module parameters receiving gradients "
                                "changed between warmup and capture."
                            )
                    _run_capture_time_hooks(callable_idx, "backward_hooks")

                static_grad_inputs = []
                grad_idx = 0
                for arg in static_input_surface:
                    if is_training and arg.requires_grad and grad_inputs is not None:
                        static_grad_inputs.append(grad_inputs[grad_idx])
                        grad_idx += 1
                    else:
                        static_grad_inputs.append(None)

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
                per_callable_returned_param_grad_clone_slots[
                    per_callable_bwd_idx
                ] = clone_slots

                # TE #1234 with the later lifetime fixes from PR #3427:
                # release graph-pool ownership after each tensor's last
                # capture-time consumer, while preserving replay addresses.
                if _reuse_graph_input_output_buffers:
                    per_callable_static_outputs[per_callable_bwd_idx] = make_weak_ref(
                        per_callable_static_outputs[per_callable_bwd_idx]
                    )
                    current_static_grad_inputs = per_callable_static_grad_inputs[
                        per_callable_bwd_idx
                    ]
                    per_callable_static_grad_inputs[per_callable_bwd_idx] = tuple(
                        make_weak_ref(grad_input)
                        if clone_slots[index] and grad_input is not None
                        else grad_input
                        for index, grad_input in enumerate(
                            current_static_grad_inputs
                        )
                    )

                    if previous_per_callable_bwd_idx is not None:
                        previous_idx = previous_per_callable_bwd_idx
                        per_callable_static_grad_inputs[previous_idx] = make_weak_ref(
                            per_callable_static_grad_inputs[previous_idx]
                        )
                    previous_per_callable_bwd_idx = per_callable_bwd_idx

                    if l_no == 0:
                        if previous_chunk_last_callable_bwd_idx is not None:
                            previous_idx = previous_chunk_last_callable_bwd_idx
                            per_callable_static_grad_inputs[
                                previous_idx
                            ] = make_weak_ref(
                                per_callable_static_grad_inputs[previous_idx]
                            )
                        previous_chunk_last_callable_bwd_idx = per_callable_bwd_idx

                    # The per-callable containers now own all tensors that
                    # must survive capture. Drop local strong references so
                    # weak-refed graph buffers can return to the shared pool
                    # before the next capture step.
                    del current_static_grad_inputs
                    del static_outputs, static_grad_inputs, grad_inputs, outputs_grad
            bwd_idx[m_chunk] += 1
    # Every per_callable list now describes invocation i.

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
    ) -> tuple[Callable[..., object], Callable[[], None], Callable[[], None]]:
        is_reset = False

        def ensure_not_reset() -> None:
            """Reject replay after this callable's graph state has been released."""
            if is_reset:
                raise RuntimeError(
                    "This graphed callable has been reset and can no longer be used."
                )

        class Graphed(torch.autograd.Function):
            @staticmethod
            # pyrefly: ignore [bad-override]
            def forward(
                ctx: typing.Any,
                cuda_graph_stream: torch.cuda.Stream,
                cuda_graph_event: torch.cuda.Event | None,
                *inputs: Tensor,
            ) -> tuple[Tensor | None, ...]:
                ensure_not_reset()

                ctx.cuda_graph_stream = cuda_graph_stream
                ctx.cuda_graph_event = cuda_graph_event
                # At this stage, only the user args may (potentially) be new tensors.
                for i in range(len_user_args):
                    if static_input_surface[i].data_ptr() != inputs[i].data_ptr():
                        static_input_surface[i].copy_(inputs[i])
                if cuda_graph_stream != torch.cuda.current_stream():
                    cuda_graph_stream.wait_stream(torch.cuda.current_stream())
                    with cuda_graph_stream:
                        fwd_graph.replay()
                    if cuda_graph_event is not None:
                        torch.cuda.current_stream().wait_event(cuda_graph_event)
                    else:
                        torch.cuda.current_stream().wait_stream(cuda_graph_stream)
                else:
                    fwd_graph.replay()
                if not isinstance(static_outputs, tuple):
                    raise AssertionError(
                        f"static_outputs must be tuple, got {type(static_outputs)}"
                    )
                return tuple(
                    output.detach() if output is not None else None
                    for output in static_outputs
                )

            @staticmethod
            @torch.autograd.function.once_differentiable
            # pyrefly: ignore [bad-override]
            def backward(
                ctx: object, *grads: Tensor | None
            ) -> tuple[Tensor | None, ...]:
                ensure_not_reset()

                if not is_training:
                    raise RuntimeError(
                        "This callable was graphed in inference mode; "
                        "its graphed backward is not supported."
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
                if ctx.cuda_graph_stream != torch.cuda.current_stream():
                    ctx.cuda_graph_stream.wait_stream(torch.cuda.current_stream())
                    with ctx.cuda_graph_stream:
                        bwd_graph.replay()
                    if ctx.cuda_graph_event is not None:
                        torch.cuda.current_stream().wait_event(ctx.cuda_graph_event)
                    else:
                        torch.cuda.current_stream().wait_stream(ctx.cuda_graph_stream)
                else:
                    bwd_graph.replay()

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
                return (None, None) + tuple(grad_inputs)

        def functionalized(*user_args: object, **user_kwargs: object) -> object:
            ensure_not_reset()

            # The replay stream first waits for the caller stream. An optional
            # external event recorded inside the graph can provide the return
            # synchronization point; otherwise the caller waits for the full
            # replay stream.
            cuda_graph_stream = user_kwargs.pop(
                "cuda_graph_stream", torch.cuda.current_stream()
            )
            cuda_graph_event = user_kwargs.pop("cuda_graph_event", None)

            # Runs the autograd function with inputs == all inputs to the graph
            # that might require grad (positional leaves + sampled-keyword
            # leaves + module parameters). Module params must not change after
            # capture.
            if not kwargs_keys and user_kwargs:
                raise TypeError(
                    "got unexpected keyword arguments "
                    f"{sorted(user_kwargs)}; this callable was graphed without "
                    "sample_kwargs"
                )
            for key in kwargs_keys:
                if key not in user_kwargs:
                    raise TypeError(
                        f"Keyword argument {key!r} was in sample_kwargs at capture "
                        "time but was not provided at replay."
                    )

            flatten_user_args, replay_args_spec = torch.utils._pytree.tree_flatten(
                user_args
            )
            flatten_user_kwargs, replay_kwargs_spec = torch.utils._pytree.tree_flatten(
                [user_kwargs[key] for key in kwargs_keys]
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
            if not all(isinstance(value, torch.Tensor) for value in flatten_user_args):
                raise TypeError("Every replay input leaf must be a Tensor.")
            if len(flatten_user_args) != len_user_args:
                raise ValueError(
                    f"Replay got {len(flatten_user_args)} input tensors but the "
                    f"graph was captured with {len_user_args}."
                )

            out = Graphed.apply(
                cuda_graph_stream,
                cuda_graph_event,
                *(tuple(flatten_user_args) + module_params),
            )
            return torch.utils._pytree.tree_unflatten(out, output_unflatten_spec)

        def release_static_state() -> None:
            """Release per-callable state captured by replay closures."""
            nonlocal fwd_graph, bwd_graph, is_reset
            nonlocal module_params
            nonlocal static_input_surface, static_outputs
            nonlocal static_grad_outputs, static_grad_inputs

            is_reset = True

            # Drop the per-callable references that can own graph-pool storage.
            fwd_graph = None  # type: ignore[assignment]
            bwd_graph = None  # type: ignore[assignment]
            module_params = ()
            static_input_surface = ()
            static_outputs = ()
            static_grad_outputs = ()
            static_grad_inputs = ()

        return functionalized, release_static_state, ensure_not_reset

    def make_graphed_attribute_functions(
        graph_idx: int,
        release_static_state: Callable[[], None],
    ) -> Callable[[], None]:
        """Bind graph lifetime control to one captured invocation."""

        # Snapshot per-callable state so returned closures do not retain the
        # outer per-callable containers.
        fwd_graph = fwd_graphs[graph_idx]
        bwd_graph = bwd_graphs[graph_idx]

        def reset() -> None:
            """Release this invocation's captured CUDA graphs."""
            nonlocal fwd_graph, bwd_graph

            for graph in (fwd_graph, bwd_graph):
                if graph is not None:
                    graph.reset()

            fwd_graph = None  # type: ignore[assignment]
            bwd_graph = None  # type: ignore[assignment]
            release_static_state()

        return reset

    # Put together the final graphed callables
    ret: list[_ModuleOrCallable] = []
    for i, func in enumerate(per_callable_invocation_callables):
        graphed, release_static_state, ensure_not_reset = make_graphed_autograd_function(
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
            per_callable_returned_param_grad_clone_slots[i]
            if per_callable_returned_param_grad_clone_slots[i] is not None
            else _returned_param_grad_clone_slots(
                per_callable_static_grad_inputs[i], per_callable_module_params[i]
            ),
        )

        if isinstance(func, torch.nn.Module):

            def make_graphed_forward(
                func: torch.nn.Module,
                graph_training_state: bool,
                graphed: Callable[_P, _R],
                orig_fwd: Callable[_P, _R],
                ensure_not_reset: Callable[[], None],
            ) -> Callable[_P, _R]:
                def new_fwd(*user_args: _P.args, **user_kwargs: _P.kwargs) -> _R:
                    ensure_not_reset()

                    # If the module's training-or-eval state matches what we graphed,
                    # run the graph, otherwise run the original forward method
                    if func.training == graph_training_state:
                        return graphed(*user_args, **user_kwargs)
                    else:
                        return orig_fwd(*user_args, **user_kwargs)

                return new_fwd

            forward = make_graphed_forward(
                func,
                func.training,
                graphed,
                func.forward,
                ensure_not_reset,
            )
            if order_was_none:
                func.forward = forward
                ret.append(func)
            else:
                ret.append(forward)
        else:
            ret.append(graphed)

        reset_func = make_graphed_attribute_functions(
            i,
            release_static_state,
        )
        setattr(ret[-1], "reset", reset_func)

    if just_one_callable:
        return ret[0]

    return tuple(ret)


@overload
def make_graphed_callables(
    callables: _ModuleOrCallable,
    sample_args: tuple[Tensor, ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    *,
    sample_kwargs: dict[str, object] | None = None,
    _order: list[int] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    retain_graph_in_backward: bool = False,
    _reuse_graph_input_output_buffers: bool = False,
    clone_param_grads_on_return: bool = True,
    extra_generators: Sequence[torch.Generator] | None = None,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
) -> _ModuleOrCallable: ...


@overload
def make_graphed_callables(
    callables: tuple[_ModuleOrCallable, ...],
    sample_args: tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    *,
    sample_kwargs: tuple[dict[str, object], ...] | None = None,
    _order: list[int] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    retain_graph_in_backward: bool = False,
    _reuse_graph_input_output_buffers: bool = False,
    clone_param_grads_on_return: bool = True,
    extra_generators: Sequence[torch.Generator] | None = None,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
) -> tuple[_ModuleOrCallable, ...]: ...


def make_graphed_callables(
    callables: _ModuleOrCallable | tuple[_ModuleOrCallable, ...],
    sample_args: tuple[Tensor, ...] | tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _POOL_HANDLE | None = None,
    *,
    sample_kwargs: dict[str, object] | tuple[dict[str, object], ...] | None = None,
    _order: list[int] | None = None,
    _num_layers_per_chunk: int | list[int] | None = None,
    retain_graph_in_backward: bool = False,
    _reuse_graph_input_output_buffers: bool = False,
    clone_param_grads_on_return: bool = True,
    extra_generators: Sequence[torch.Generator] | None = None,
    pre_warmup_hook: Callable[[], None] | None = None,
    post_warmup_hook: Callable[[], None] | None = None,
    capture_time_hooks: list[_CaptureTimeHooks | None] | None = None,
) -> _ModuleOrCallable | tuple[_ModuleOrCallable, ...]:
    r"""Accept callables (functions or :class:`nn.Module<torch.nn.Module>`\ s) and returns graphed versions.

    Each graphed callable's forward pass runs its source callable's
    forward CUDA work as a CUDA graph inside a single autograd node.

    The graphed callable's forward pass also appends
    a backward node to the autograd graph. During backward, this node runs the
    callable's backward work as a CUDA graph.

    Therefore, each graphed callable should be a drop-in replacement for its source callable
    in an autograd-enabled training loop.

    See :ref:`Partial-network capture<partial-network-capture>` for detailed use and constraints.

    If you pass a tuple of several callables, their captures will use the same memory pool.
    See :ref:`Graph memory management<graph-memory-management>` for when this is appropriate.

    Arguments:
        callables (torch.nn.Module or Python function, or tuple of these): Callable or callables to graph.
            See :ref:`Graph memory management<graph-memory-management>` for when passing a tuple of callables
            is appropriate.  If you pass a tuple of callables, their order in the tuple must be the same order
            they'll run in the live workload.
        sample_args (tuple of Tensors, or tuple of tuples of Tensors): Samples args for each callable.
            If a single callable was passed, ``sample_args`` must be a single tuple of argument Tensors.
            If a tuple of callables was passed, ``sample_args`` must be tuple of tuples of argument Tensors.
        num_warmup_iters (int): The number of warmup iterations. Each iteration
            executes the complete canonical schedule; inference mode runs only
            its forward steps. Zero warmup iterations are supported once the caller
            has completed any required lazy initialization. Currently,
            DataDistributedParallel needs 11 iterations for warm up. Default: 3.
        allow_unused_input (bool): If False, specifying inputs that were not used when computing outputs
            (and therefore their grad is always zero) is an error. Defaults to False.
        pool (optional): Token (returned by :func:`~torch.cuda.graph_pool_handle` or
            :meth:`other_Graph_instance.pool()<torch.cuda.CUDAGraph.pool>`) that hints this graph may share memory
            with the indicated pool.  See :ref:`Graph memory management<graph-memory-management>`.
        sample_kwargs (dict, or tuple of dicts, optional): Sample keyword-input
            pytrees for each callable. Their Tensor leaves join the static input
            surface in capture-time key order. Replay requires the same keys and
            the same positional and sampled-keyword pytree structures; top-level
            keyword order is irrelevant. Additional replay keywords are ignored
            only when at least one keyword was sampled. Default: ``None``.
        _order (list of int, optional): Ordered model-chunk schedule. Positive
            entries run a chunk forward and negative entries run its backward.
            With an explicit schedule, ``sample_args`` and ``sample_kwargs`` use
            chunk-major, then microbatch, then layer layout. Returned callables
            follow that invocation layout and module ``forward`` methods are not
            replaced. Default: ``None`` (one synthetic chunk and microbatch).
        _num_layers_per_chunk (int or list of int, optional): Number of callable
            layers in each model chunk. One integer applies to every chunk; when
            omitted, equal chunk sizes are derived from invocation samples.
        retain_graph_in_backward (bool): Preserve the capture-time autograd
            graph after backward capture for later capture-time consumers.
            This does not enable higher-order differentiation through replayed
            graphed callables. Default: ``False``.
        _reuse_graph_input_output_buffers (bool): Reuse compatible static input
            buffers after their scheduled backward consumes them, deduplicate
            grad-output buffers by flattened signature, and retain non-owning
            views after graph-owned output and gradient lifetimes end. Requires
            an explicit ``_order`` in training mode; replay must follow that
            captured schedule. Default: ``False``.
        clone_param_grads_on_return (bool): Clone parameter gradients before
            returning them from graphed backward. This prevents ``param.grad``
            and retained hook tensors from aliasing static CUDA-graph buffers
            that a later replay can overwrite. Parameters with a true
            ``skip_backward_post_hook`` attribute opt out. Setting this to
            ``False`` restores static-buffer aliasing and requires callers to
            consume gradients before replay. Default: ``True``.
        extra_generators (sequence of torch.Generator, optional): Additional
            CUDA generators used by captured random operations. Each generator
            is registered with every forward and backward graph. Duplicate
            objects, including the current default CUDA generator, are handled
            once. All generators must belong to the current capture device.
            Their states, together with the default generator state, are
            restored after successful or failed graph construction. Changing
            this generator set requires a new capture. Default: ``None``.
        pre_warmup_hook (callable, optional): A zero-argument callback invoked
            once, immediately before the complete warmup phase. Default:
            ``None``.
        post_warmup_hook (callable, optional): A zero-argument callback invoked
            once, immediately after the complete warmup phase. Default:
            ``None``.
        capture_time_hooks (list of dicts, optional): One hook dictionary per
            callable. Supported keys are ``forward_pre_hooks``,
            ``forward_hooks``, ``backward_pre_hooks``, and ``backward_hooks``;
            each value is a mapping of hook identifiers to callbacks. Each
            callback receives the original callable, runs outside CUDA graph
            context, and must return ``None``. Default: ``None``.

    Replay-time keyword arguments:
        cuda_graph_stream (torch.cuda.Stream, optional): Replay both forward
            and backward graphs on this stream. The replay stream first waits
            for the caller stream. If omitted, replay uses the current caller
            stream.
        cuda_graph_event (torch.cuda.Event, optional): A user-managed external
            event, created with ``torch.cuda.Event(external=True)`` and
            recorded by work inside the captured graph. With a non-current
            replay stream, the caller waits for this event after replay is
            enqueued instead of waiting for the entire replay stream. If
            omitted, the caller waits for the full replay stream.

    Returned callable methods:
        reset(): Release this invocation's captured forward and backward CUDA
            graphs together with captured static tensor and parameter
            references. Reset is idempotent and terminal: subsequent forward,
            backward, and eager-fallback entry points raise the same
            ``RuntimeError``. Plain callables and explicit-``_order`` wrappers
            can be captured again from their original callable. A module
            captured without explicit ``_order`` cannot be recaptured in place
            because its ``forward`` remains the retired graph wrapper; use a
            fresh module instead.

    .. note::
        The ``requires_grad`` state of each Tensor leaf in ``sample_args`` and
        ``sample_kwargs`` must match the state expected for the corresponding
        real input. Capture-time backward uses ``torch.autograd.backward`` and
        reads ``input.grad`` so activation recomputation is supported. A
        requires-grad sample must be a leaf or have ``retain_grad()`` enabled.

    .. note::
        Module callables must all have the same training state. If all are in
        evaluation mode, only forward graphs are captured. Plain Python
        callables count as training callables.

    .. warning::
        This API is in beta and may change in future releases.

    .. warning::
        Every leaf in ``sample_args`` and ``sample_kwargs`` must be a Tensor.
        Other leaf types are not allowed. Output pytrees may contain Tensor and
        ``None`` leaves.

    .. warning::
        With static buffer reuse, compatible invocations intentionally alias
        their input storage and returned output buffers remain valid only until
        the corresponding scheduled backward permits reuse. Reuse signatures
        follow TE and omit stride and ``requires_grad``; weak-reference
        reconstruction assumes contiguous storage and TE's documented dtype set.

    .. warning::
        Returned callables do not support higher order differentiation (e.g., double backward).

    .. warning::
        In any :class:`~torch.nn.Module` passed to :func:`~make_graphed_callables`, only parameters
        may be trainable. Buffers must have ``requires_grad=False``.

    .. warning::
        After you pass a :class:`torch.nn.Module` through :func:`~make_graphed_callables`,
        you may not add or remove any of that Module's parameters or buffers.

    .. warning::
        :class:`torch.nn.Module`\s passed to :func:`~torch.cuda.make_graphed_callables` must not have module hooks
        registered on them at the time they are passed. However, registering hooks on modules *after* passing them
        through :func:`~torch.cuda.make_graphed_callables` is allowed.

    .. warning::
        When running a graphed callable, positional and sampled-keyword inputs
        must have the same pytree structures they had in ``sample_args`` and
        ``sample_kwargs``.

    .. warning::
        The automatic mixed precision is supported in :func:`~torch.cuda.make_graphed_callables` only with disabled
        caching. The context manager `torch.cuda.amp.autocast()` must have `cache_enabled=False`.
    """
    canonical_extra_generators = _canonicalize_extra_generators(extra_generators)
    rng_guard = _GeneratorStateGuard(canonical_extra_generators)
    set_capture_start()
    try:
        return _make_graphed_callables(
            callables,
            sample_args,
            num_warmup_iters=num_warmup_iters,
            allow_unused_input=allow_unused_input,
            pool=pool,
            sample_kwargs=sample_kwargs,
            _order=_order,
            _num_layers_per_chunk=_num_layers_per_chunk,
            retain_graph_in_backward=retain_graph_in_backward,
            _reuse_graph_input_output_buffers=_reuse_graph_input_output_buffers,
            clone_param_grads_on_return=clone_param_grads_on_return,
            _rng_guard=rng_guard,
            pre_warmup_hook=pre_warmup_hook,
            post_warmup_hook=post_warmup_hook,
            capture_time_hooks=capture_time_hooks,
        )
    finally:
        try:
            rng_guard.restore()
        finally:
            set_capture_end()
