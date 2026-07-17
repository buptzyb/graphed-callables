"""C2 CPU-tier validation and public-surface tests."""

import inspect

import pytest
import torch

import graphed_callables
from graphed_callables import make_graphed_callables


def test_base_signature_matches_torch_native():
    ours = inspect.signature(make_graphed_callables)
    native = inspect.signature(torch.cuda.make_graphed_callables)
    assert [(p.name, p.default, p.kind) for p in ours.parameters.values()] == [
        (p.name, p.default, p.kind) for p in native.parameters.values()
    ]


def test_public_docstring_is_the_pytorch_baseline_docstring():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    assert "Arguments:" in doc
    assert "sample_kwargs" not in doc


def test_preregistered_module_hooks_rejected_before_cuda():
    lin = torch.nn.Linear(4, 4)
    lin.register_forward_hook(lambda module, inputs, output: None)
    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="must not have hooks"):
        make_graphed_callables(lin, (x,))


def test_trainable_buffer_rejected_before_cuda():
    class ModuleWithTrainableBuffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buffer", torch.zeros(4).requires_grad_(True))

        def forward(self, x):
            return x + self.buffer

    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="only parameters may be trainable"):
        make_graphed_callables(ModuleWithTrainableBuffer(), (x,))


def test_non_tensor_sample_args_rejected_before_cuda():
    lin = torch.nn.Linear(4, 4)
    with pytest.raises(AssertionError, match="only Tensors"):
        make_graphed_callables(lin, (torch.randn(2, 4), 7))


def test_c2_public_api_contains_only_baseline_runtime():
    assert graphed_callables.__all__ == ["__version__", "make_graphed_callables"]
    assert not hasattr(graphed_callables, "is_graph_capturing")
