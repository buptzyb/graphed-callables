"""B3 CPU tests for graph-safe RNG registration and documentation."""

import inspect

import pytest

from graphed_callables import make_graphed_callables
from graphed_callables._te_state import _register_extra_generator_states


class _FakeGraph:
    def __init__(self):
        self.states = []

    def register_generator_state(self, state):
        self.states.append(state)


def test_every_graph_kind_registers_the_same_named_states():
    graph_groups = tuple([_FakeGraph(), _FakeGraph()] for _ in range(3))
    states = (object(), object())

    _register_extra_generator_states(*graph_groups, states)

    for group in graph_groups:
        assert [tuple(graph.states) for graph in group] == [states, states]


def test_generator_registration_rejects_mismatched_graph_groups():
    with pytest.raises(AssertionError, match="matching lengths"):
        _register_extra_generator_states(
            [_FakeGraph()],
            [_FakeGraph(), _FakeGraph()],
            [_FakeGraph()],
            (object(),),
        )


def test_rng_behavior_is_documented_without_a_new_public_argument():
    signature = inspect.signature(make_graphed_callables)
    assert "rng" not in signature.parameters
    docstring = inspect.getdoc(make_graphed_callables)
    assert "default CUDA generator" in docstring
    assert "forward, backward, and delayed-wgrad" in docstring
    assert "ordinary torch CUDA RNG state" in docstring
    assert "core-only call does not import TE" in docstring
