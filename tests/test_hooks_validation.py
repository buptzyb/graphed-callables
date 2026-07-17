"""C7 CPU validation for global warmup and capture-time hooks."""

import inspect

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables
from graphed_callables._hooks import (
    _CAPTURE_TIME_HOOK_KEYS,
    _canonicalize_capture_time_hooks,
)


def test_none_capture_hooks_fill_independent_supported_maps():
    hooks = _canonicalize_capture_time_hooks(2, None)
    assert len(hooks) == 2
    assert [tuple(entry) for entry in hooks] == [
        _CAPTURE_TIME_HOOK_KEYS,
        _CAPTURE_TIME_HOOK_KEYS,
    ]
    assert all(not hook_map for entry in hooks for hook_map in entry.values())
    assert hooks[0] is not hooks[1]
    assert all(hooks[0][key] is not hooks[1][key] for key in _CAPTURE_TIME_HOOK_KEYS)


def test_capture_hook_maps_are_copied_without_mutating_user_input():
    callback = lambda original_callable: None
    supplied = [{"forward_hooks": {"marker": callback}}]
    hooks = _canonicalize_capture_time_hooks(1, supplied)
    assert supplied == [{"forward_hooks": {"marker": callback}}]
    assert hooks[0]["forward_hooks"] == {"marker": callback}
    assert hooks[0]["forward_hooks"] is not supplied[0]["forward_hooks"]


@pytest.mark.parametrize(
    ("capture_time_hooks", "error", "message"),
    [
        ((), TypeError, "must be a list"),
        ([], ValueError, "0 entries.*1 callables"),
        ([42], TypeError, "entries must be dicts or None"),
        ([{"forward_hooks_with_kwargs": {}}], ValueError, "Unknown.*keys"),
        ([{"forward_hooks": []}], TypeError, "must be a dict"),
        ([{"forward_hooks": {"bad": 42}}], TypeError, "must be callable"),
    ],
)
def test_capture_time_hook_containers_are_validated_before_cuda(capture_time_hooks, error, message):
    linear = torch.nn.Linear(4, 4)
    args = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(error, match=message):
        make_graphed_callables(linear, args, capture_time_hooks=capture_time_hooks)


@pytest.mark.parametrize("hook_name", ["pre_warmup_hook", "post_warmup_hook"])
def test_global_warmup_hooks_must_be_callable_before_cuda(hook_name):
    kwargs = {hook_name: object()}
    with pytest.raises(TypeError, match=hook_name):
        make_graphed_callables(lambda tensor: tensor, (torch.ones(1),), **kwargs)


def test_public_hook_parameters_are_keyword_only_and_forwarded(monkeypatch):
    signature = inspect.signature(make_graphed_callables)
    for name in (
        "pre_warmup_hook",
        "post_warmup_hook",
        "capture_time_hooks",
    ):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert signature.parameters[name].default is None

    sentinel = object()
    pre = lambda: None
    post = lambda: None
    captures = [None]
    observed = {}

    def fake_make(*args, **kwargs):
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    result = make_graphed_callables(
        lambda tensor: tensor,
        (torch.ones(1),),
        pre_warmup_hook=pre,
        post_warmup_hook=post,
        capture_time_hooks=captures,
    )
    assert result is sentinel
    assert observed["pre_warmup_hook"] is pre
    assert observed["post_warmup_hook"] is post
    assert observed["capture_time_hooks"] is captures


def test_public_docstring_owns_hook_descriptions():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    arguments = doc.index("Arguments:")
    note = doc.index(".. note::")
    for name in (
        "pre_warmup_hook",
        "post_warmup_hook",
        "capture_time_hooks",
    ):
        assert arguments < doc.index(name) < note
    internal_doc = inspect.getdoc(graph_module._make_graphed_callables)
    assert all(
        name not in internal_doc
        for name in (
            "pre_warmup_hook",
            "post_warmup_hook",
            "capture_time_hooks",
        )
    )


def test_preregistered_module_backward_pre_hooks_are_rejected_before_cuda():
    linear = torch.nn.Linear(4, 4)
    linear.register_full_backward_pre_hook(lambda module, grad_output: None)
    with pytest.raises(AssertionError, match="must not have hooks"):
        make_graphed_callables(linear, (torch.randn(2, 4, requires_grad=True),))
