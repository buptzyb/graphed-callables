"""C13 CPU validation for TE PR #2937 gradient-lifetime policy."""

import inspect

import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


def test_clone_parameter_is_keyword_only_public_and_defaults_true():
    parameters = inspect.signature(make_graphed_callables).parameters
    parameter = parameters["clone_param_grads_on_return"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is True
    assert "_clone_param_grads_on_return" not in parameters
    assert list(parameters).index("extra_generators") == (
        list(parameters).index("clone_param_grads_on_return") + 1
    )


def test_public_wrapper_forwards_clone_policy(monkeypatch):
    observed = {}
    sentinel = object()

    def fake_make(*args, **kwargs):
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    result = make_graphed_callables(
        lambda value: value,
        (torch.ones(1),),
        clone_param_grads_on_return=False,
    )
    assert result is sentinel
    assert observed["clone_param_grads_on_return"] is False


def test_public_docstring_owns_clone_policy_description():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    assert (
        doc.index("Arguments:") < doc.index("clone_param_grads_on_return") < doc.index(".. note::")
    )
    normalized = " ".join(doc.split())
    assert "static CUDA-graph buffers" in normalized
    assert "skip_backward_post_hook" in normalized
    assert "clone_param_grads_on_return" not in inspect.getdoc(graph_module._make_graphed_callables)
