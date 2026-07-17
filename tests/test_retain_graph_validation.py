"""C10 CPU validation for ``retain_graph_in_backward``."""

import inspect

import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


def test_retain_graph_parameter_is_keyword_only_and_defaults_false():
    parameter = inspect.signature(make_graphed_callables).parameters[
        "retain_graph_in_backward"
    ]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is False


def test_public_wrapper_forwards_retain_graph_policy(monkeypatch):
    observed = {}
    sentinel = object()

    def fake_make(*args, **kwargs):
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    result = make_graphed_callables(
        lambda value: value,
        (torch.ones(1),),
        retain_graph_in_backward=True,
    )
    assert result is sentinel
    assert observed["retain_graph_in_backward"] is True


def test_public_docstring_owns_retain_graph_description():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    assert (
        doc.index("Arguments:")
        < doc.index("retain_graph_in_backward")
        < doc.index(".. note::")
    )
    assert "retain_graph_in_backward" not in inspect.getdoc(
        graph_module._make_graphed_callables
    )
