"""B3 CPU tests for TE tracker discovery and documentation."""

import inspect
from types import SimpleNamespace

import torch

from graphed_callables import make_graphed_callables
from graphed_callables._te_state import _get_te_tracker_generators


def test_tracker_discovery_filters_legacy_states_and_deduplicates_identity():
    first = torch.Generator()
    second = torch.Generator()
    runtime = SimpleNamespace(
        graph_safe_rng_available=lambda: True,
        get_all_rng_states=lambda: {
            "first": first,
            "duplicate": first,
            "legacy-tensor": torch.tensor([1, 2, 3]),
            "second": second,
        },
    )

    discovered = _get_te_tracker_generators(runtime)

    assert discovered == (first, second)


def test_tracker_discovery_falls_back_when_graph_safe_api_is_unavailable():
    assert _get_te_tracker_generators(None) == ()
    assert _get_te_tracker_generators(SimpleNamespace()) == ()
    assert _get_te_tracker_generators(
        SimpleNamespace(
            graph_safe_rng_available=lambda: False,
            get_all_rng_states=lambda: {"unused": torch.Generator()},
        )
    ) == ()


def test_tensor_form_legacy_tracker_is_not_treated_as_generators():
    runtime = SimpleNamespace(
        graph_safe_rng_available=lambda: True,
        get_all_rng_states=lambda: {"legacy": torch.tensor([1, 2, 3])},
    )
    assert _get_te_tracker_generators(runtime) == ()


def test_rng_behavior_is_documented_as_an_existing_public_extension():
    signature = inspect.signature(make_graphed_callables)
    assert "extra_generators" in signature.parameters
    assert "te_generators" not in signature.parameters
    docstring = inspect.getdoc(make_graphed_callables)
    normalized = " ".join(docstring.split())
    assert "merged by identity with ``extra_generators``" in normalized
    assert "Tensor-form legacy tracker states are ignored" in normalized
    assert "does not scan Python objects" in normalized
    assert "must be passed through ``extra_generators``" in normalized
    assert "without importing TE on ordinary calls" in normalized
