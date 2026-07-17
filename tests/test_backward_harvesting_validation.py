"""C11 CPU validation for backward-based gradient harvesting."""

import pytest
import torch

from graphed_callables import make_graphed_callables
from graphed_callables.graph import _none_grad_context_wrapper


def test_none_grad_context_restores_duplicate_input_after_exception():
    value = torch.randn(2, 4, requires_grad=True)
    original_grad = torch.full_like(value, 3.0)
    value.grad = original_grad

    with pytest.raises(RuntimeError, match="capture failed"):
        with _none_grad_context_wrapper((value, value)):
            assert value.grad is None
            value.grad = torch.ones_like(value)
            raise RuntimeError("capture failed")

    assert value.grad is original_grad


def test_non_leaf_requires_grad_positional_sample_rejected_before_cuda():
    linear = torch.nn.Linear(4, 4)
    leaf = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="must be leaf tensors or have retain_grad"):
        make_graphed_callables(linear, (leaf * 2,))


def test_non_leaf_requires_grad_keyword_sample_rejected_before_cuda():
    def scale(value, factor):
        return value * factor

    value = torch.randn(2, 4, requires_grad=True)
    factor = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="must be leaf tensors or have retain_grad"):
        make_graphed_callables(
            scale,
            (value,),
            sample_kwargs={"factor": factor * 2},
        )


def test_public_docstring_documents_backward_harvesting_and_none_outputs():
    normalized = " ".join(make_graphed_callables.__doc__.split())
    assert "torch.autograd.backward" in normalized
    assert "retain_grad()" in normalized
    assert "Output pytrees may contain Tensor and ``None`` leaves" in normalized
