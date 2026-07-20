"""C9 CPU validation for sample_kwargs and replay input pytrees."""

import inspect

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


def test_sample_kwargs_is_first_keyword_only_extension():
    parameters = list(inspect.signature(make_graphed_callables).parameters.values())
    assert [parameter.name for parameter in parameters] == [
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
    assert parameters[5].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters[5].default is None


def test_sample_kwargs_count_must_match_callables_before_cuda():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    args = ((torch.randn(2, 4, requires_grad=True),),) * 2
    with pytest.raises(ValueError, match="1 sample_kwargs for 2 callables"):
        make_graphed_callables(
            modules,
            args,
            sample_kwargs=({"scale": torch.ones(1)},),
        )


def test_sample_kwargs_container_types_are_validated_before_cuda():
    linear = torch.nn.Linear(4, 4)
    args = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(TypeError, match="single callable.*dict"):
        make_graphed_callables(linear, args, sample_kwargs=())
    with pytest.raises(TypeError, match="tuple of dicts"):
        make_graphed_callables((linear,), (args,), sample_kwargs={})


def test_sample_kwargs_keys_must_be_strings_before_cuda():
    linear = torch.nn.Linear(4, 4)
    args = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(TypeError, match="keys must all be strings"):
        make_graphed_callables(
            linear,
            args,
            sample_kwargs={1: torch.ones(1)},
        )


def test_non_tensor_sample_kwargs_leaf_is_rejected_before_cuda():
    linear = torch.nn.Linear(4, 4)
    with pytest.raises(AssertionError, match="only Tensors"):
        make_graphed_callables(
            linear,
            (torch.randn(2, 4, requires_grad=True),),
            sample_kwargs={"payload": {"bad_leaf": "not a tensor"}},
        )


def test_public_wrapper_forwards_sample_kwargs_identity(monkeypatch):
    sample_kwargs = {"scale": torch.ones(1)}
    sentinel = object()
    observed = {}

    def fake_make(*args, **kwargs):
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    result = make_graphed_callables(
        lambda value, scale: value * scale,
        (torch.ones(1),),
        sample_kwargs=sample_kwargs,
    )
    assert result is sentinel
    assert observed["sample_kwargs"] is sample_kwargs


def test_public_docstring_owns_sample_kwargs_description():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    assert doc.index("Arguments:") < doc.index("sample_kwargs") < doc.index(".. note::")
    normalized = " ".join(doc.split())
    assert "same positional and sampled-keyword pytree structures" in normalized
    assert "sample_kwargs" not in inspect.getdoc(graph_module._make_graphed_callables)
