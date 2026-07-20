"""C8 CPU validation for training-state and zero-warmup boundaries."""

import inspect

import pytest
import torch

from graphed_callables import make_graphed_callables


def test_mixed_training_and_inference_modules_are_rejected_before_cuda():
    training = torch.nn.Linear(4, 4)
    inference = torch.nn.Linear(4, 4).eval()
    args = (
        (torch.randn(2, 4, requires_grad=True),),
        (torch.randn(2, 4),),
    )
    with pytest.raises(RuntimeError, match="all in training or all in inference"):
        make_graphed_callables((training, inference), args)


def test_plain_callable_counts_as_training_for_mode_consistency():
    inference = torch.nn.Linear(4, 4).eval()
    args = ((torch.randn(2, 4),), (torch.randn(2, 4),))
    with pytest.raises(RuntimeError, match="all in training or all in inference"):
        make_graphed_callables((lambda tensor: tensor, inference), args)


def test_public_signature_extensions():
    signature = inspect.signature(make_graphed_callables)
    assert list(signature.parameters) == [
        "callables",
        "sample_args",
        "num_warmup_iters",
        "allow_unused_input",
        "pool",
        "sample_kwargs",
        "enabled",
        "calibrating",
        "recipe",
        "amax_reduction_group",
        "cache_quantized_params",
        "_order",
        "_num_layers_per_chunk",
        "retain_graph_in_backward",
        "_reuse_graph_input_output_buffers",
        "clone_param_grads_on_return",
        "extra_generators",
        "pre_warmup_hook",
        "post_warmup_hook",
        "capture_time_hooks",
    ]


def test_public_docstring_documents_mode_and_zero_warmup_boundaries():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    normalized = " ".join(doc.split())
    assert "Zero warmup iterations are supported" in normalized
    assert "only forward graphs are captured" in normalized
    assert "Plain Python callables count as training" in normalized
