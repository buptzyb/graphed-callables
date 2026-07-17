"""CPU validation for C14 static-buffer reuse and helper boundaries."""

import inspect

import pytest
import torch

from graphed_callables import make_graphed_callables
from graphed_callables._buffers import (
    _grad_output_signature,
    _sample_signature,
    _torch_dtype_to_np_typestr,
    make_weak_ref,
)


def test_buffer_reuse_requires_explicit_order():
    module = torch.nn.Linear(4, 4)
    sample = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(ValueError, match="_order.*must be provided"):
        make_graphed_callables(
            module,
            (sample,),
            _reuse_graph_input_output_buffers=True,
        )


def test_buffer_reuse_requires_training_mode():
    module = torch.nn.Linear(4, 4).eval()
    sample_args = ((torch.randn(2, 4),),)
    with pytest.raises(RuntimeError, match="only available in training"):
        make_graphed_callables(
            (module,),
            sample_args,
            _order=[1, -1],
            _reuse_graph_input_output_buffers=True,
        )


def test_public_signature_places_reuse_before_clone_policy():
    parameters = list(inspect.signature(make_graphed_callables).parameters)
    assert parameters.index("retain_graph_in_backward") < parameters.index(
        "_reuse_graph_input_output_buffers"
    )
    assert parameters.index("_reuse_graph_input_output_buffers") < parameters.index(
        "clone_param_grads_on_return"
    )
    assert (
        inspect.signature(make_graphed_callables)
        .parameters["_reuse_graph_input_output_buffers"]
        .default
        is False
    )


def test_sample_signature_is_top_level_key_order_independent_but_pytree_sensitive():
    value = torch.randn(2, 4)
    scale = torch.randn(2, 4)
    bias = torch.randn(2, 4)
    first = _sample_signature(
        (value,),
        {"scale": scale, "bias": bias},
    )
    reordered = _sample_signature(
        (value,),
        {"bias": bias, "scale": scale},
    )
    list_payload = _sample_signature(
        (value,),
        {"payload": [bias, scale]},
    )
    assert first == reordered
    assert first != list_payload


def test_grad_output_signature_preserves_flattened_slot_kinds():
    grad = torch.randn(2, 4, requires_grad=True)
    no_grad = torch.randn(2, 4)
    assert _grad_output_signature((grad, None, no_grad)) == (
        ("grad", grad.shape, grad.dtype, grad.layout),
        ("none",),
        ("no_grad",),
    )
    assert _grad_output_signature((None, grad)) != _grad_output_signature(
        (grad, None)
    )


def test_weak_ref_helper_validation_without_cuda():
    cpu_tensor = torch.randn(2, 4)
    assert make_weak_ref(cpu_tensor) is cpu_tensor
    assert _torch_dtype_to_np_typestr(torch.int16) == "<i2"
    with pytest.raises(TypeError, match="Unsupported dtype"):
        _torch_dtype_to_np_typestr(torch.float64)
    with pytest.raises(TypeError, match="Invalid type object"):
        make_weak_ref(object())


def test_sample_signature_rejects_non_tensor_leaves():
    with pytest.raises(AssertionError, match="only Tensors"):
        _sample_signature((torch.ones(1),), {"payload": {"count": 1}})
