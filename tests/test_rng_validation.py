"""C6 CPU-tier validation for explicit graph-safe generators."""

import inspect

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables
from graphed_callables._rng import (
    _canonicalize_extra_generators,
    _deduplicate_generators,
    _register_extra_generators,
)


class _FakeGraph:
    def __init__(self):
        self.generators = []

    def register_generator_state(self, generator):
        self.generators.append(generator)


def test_extra_generators_is_immediately_before_warmup_hooks():
    parameters = inspect.signature(make_graphed_callables).parameters
    names = list(parameters)
    extra_index = names.index("extra_generators")
    assert names.index("sample_kwargs") < extra_index
    assert names[extra_index + 1] == "pre_warmup_hook"
    assert parameters["extra_generators"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["extra_generators"].default is None


@pytest.mark.parametrize("bad", (object(), "generator", iter(())))
def test_extra_generators_requires_a_sequence_before_cuda(monkeypatch, bad):
    called = False

    def fake_make(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    with pytest.raises(TypeError, match="must be a sequence"):
        make_graphed_callables(lambda value: value, (torch.ones(1),), extra_generators=bad)
    assert called is False


def test_extra_generator_entries_are_validated_before_cuda(monkeypatch):
    monkeypatch.setattr(
        graph_module,
        "_make_graphed_callables",
        lambda *_args, **_kwargs: pytest.fail("internal helper should not run"),
    )
    with pytest.raises(TypeError, match="entry 0 has type object"):
        make_graphed_callables(
            lambda value: value,
            (torch.ones(1),),
            extra_generators=[object()],
        )
    with pytest.raises(ValueError, match="must be CUDA generators"):
        make_graphed_callables(
            lambda value: value,
            (torch.ones(1),),
            extra_generators=(torch.Generator(device="cpu"),),
        )


def test_identity_deduplication_preserves_first_use():
    first = object()
    second = object()
    assert _deduplicate_generators((first, second), (first,), (second, first)) == (
        first,
        second,
    )


def test_registration_covers_every_graph_group_and_rejects_shape_drift():
    generators = (object(), object())
    graph_groups = tuple([_FakeGraph(), _FakeGraph()] for _ in range(2))
    _register_extra_generators(generators, *graph_groups)
    for group in graph_groups:
        assert [tuple(graph.generators) for graph in group] == [generators, generators]

    with pytest.raises(AssertionError, match="matching lengths"):
        _register_extra_generators(
            generators,
            [_FakeGraph()],
            [_FakeGraph(), _FakeGraph()],
        )
    with pytest.raises(AssertionError, match="At least one"):
        _register_extra_generators(generators)


def test_none_canonicalizes_without_cuda_and_public_docstring_owns_contract():
    assert _canonicalize_extra_generators(None) == ()
    docstring = inspect.getdoc(make_graphed_callables)
    assert docstring is not None
    assert docstring.index("Arguments:") < docstring.index("extra_generators")
    normalized = " ".join(docstring.split())
    assert (
        "registered with every forward, backward, and delayed weight-gradient graph"
        in normalized
    )
    assert "current capture device" in normalized
    assert "Changing this generator set requires a new capture" in normalized
    assert "extra_generators" not in inspect.getdoc(graph_module._make_graphed_callables)


def test_public_wrapper_restores_capture_state_when_internal_validation_fails():
    with pytest.raises(ValueError, match="same length"):
        make_graphed_callables(
            (lambda value: value, lambda value: value),
            ((torch.ones(1),),),
        )
    assert graph_module.is_graph_capturing() is False
