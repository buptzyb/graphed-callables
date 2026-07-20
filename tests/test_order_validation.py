"""C12 CPU validation for explicit ordered schedules."""

import inspect

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


def _linear_args(count: int):
    return tuple((torch.randn(2, 4, requires_grad=True),) for _ in range(count))


def test_order_parameters_are_keyword_only_and_forwarded(monkeypatch):
    parameters = inspect.signature(make_graphed_callables).parameters
    assert list(parameters) == [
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
    for name in ("_order", "_num_layers_per_chunk"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is None

    observed = {}
    sentinel = object()

    def fake_make(*args, **kwargs):
        observed.update(kwargs)
        return sentinel

    order = [1, -1]
    layers = [1]
    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    result = make_graphed_callables(
        (lambda value: value,),
        ((torch.ones(1),),),
        _order=order,
        _num_layers_per_chunk=layers,
        _reuse_graph_input_output_buffers=True,
    )
    assert result is sentinel
    assert observed["_order"] is order
    assert observed["_num_layers_per_chunk"] is layers
    assert observed["_reuse_graph_input_output_buffers"] is True


@pytest.mark.parametrize(
    ("order", "error", "message"),
    [
        ((1, -1), TypeError, "must be a list"),
        ([], ValueError, "must not be empty"),
        ([True, -1], ValueError, "finite, non-zero numbers"),
        ([float("inf"), -1], ValueError, "finite, non-zero numbers"),
        ([float("nan"), -1], ValueError, "finite, non-zero numbers"),
        ([10**1000, -1], ValueError, "expected num_model_chunks"),
        ([1.5, -1], ValueError, "negative wgrad half-steps"),
        ([1, -1.25], ValueError, "negative wgrad half-steps"),
        ([1, 0, -1], ValueError, "entries must be non-zero"),
        ([-1, -1], ValueError, "at least one forward"),
        ([1, 2, -1], ValueError, "expected num_model_chunks"),
        ([1, 2, -1, -1], ValueError, "chunk 1 must appear"),
    ],
)
def test_invalid_order_is_rejected_before_cuda(order, error, message):
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    with pytest.raises(error, match=message):
        make_graphed_callables(modules, _linear_args(2), _order=order)


def test_wgrad_half_step_boundaries_are_rejected_before_cuda():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    samples = _linear_args(2)
    order = [1, 2, -2, -2.5, -1, -1.5]
    with pytest.raises(ValueError, match="must be provided.*half-steps"):
        make_graphed_callables(modules, samples, _order=order)
    with pytest.raises(ValueError, match="exactly one layer"):
        make_graphed_callables(
            modules,
            samples,
            _order=order,
            _num_layers_per_chunk=[2, 1],
        )
    with pytest.raises(RuntimeError, match="training mode.*backward_dw"):
        make_graphed_callables(
            tuple(module.eval() for module in modules),
            samples,
            _order=order,
            _num_layers_per_chunk=[1, 1],
        )


def test_explicit_order_requires_tuple_callables():
    with pytest.raises(ValueError, match="requires a tuple of callables"):
        make_graphed_callables(
            torch.nn.Linear(4, 4),
            _linear_args(1)[0],
            _order=[1, -1],
        )


@pytest.mark.parametrize(
    ("layers", "error", "message"),
    [
        (0, ValueError, "entries must be positive"),
        (True, TypeError, "must be an int, a list of ints, or None"),
        ([1], ValueError, "list of 2 integers"),
        ([1, 0], ValueError, "positive integers"),
        ([1, True], ValueError, "positive integers"),
    ],
)
def test_invalid_num_layers_per_chunk_is_rejected_before_cuda(layers, error, message):
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    with pytest.raises(error, match=message):
        make_graphed_callables(
            modules,
            _linear_args(2),
            _order=[1, 2, -2, -1],
            _num_layers_per_chunk=layers,
        )


def test_callable_count_must_match_explicit_chunk_layout():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match="Callables should have 3 entries"):
        make_graphed_callables(
            modules,
            _linear_args(3),
            _order=[1, 2, -2, -1],
            _num_layers_per_chunk=[2, 1],
        )


def test_sample_count_must_match_explicit_microbatch_layout():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match="Expected 4 sample_args"):
        make_graphed_callables(
            modules,
            _linear_args(3),
            _order=[1, 2, 1, 2, -2, -1, -2, -1],
            _num_layers_per_chunk=1,
        )


def test_sample_kwargs_count_matches_invocations_not_layers():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match="sample_kwargs and sample_args"):
        make_graphed_callables(
            modules,
            _linear_args(4),
            sample_kwargs=({}, {}),
            _order=[1, 2, 1, 2, -2, -1, -2, -1],
        )


def test_public_docstring_owns_order_descriptions():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    assert doc.index("Arguments:") < doc.index("_order") < doc.index(".. note::")
    normalized_doc = " ".join(doc.split())
    assert "chunk-major, then microbatch, then layer layout" in normalized_doc
    assert "negative half-step" in normalized_doc
    assert "backward_dw()" in doc
    internal_doc = inspect.getdoc(graph_module._make_graphed_callables)
    assert "_order" not in internal_doc


def test_internal_source_keeps_two_explicit_schedule_loops():
    source = inspect.getsource(graph_module._make_graphed_callables)
    assert source.count("for c_id in _order:") == 1
    assert source.count("for i, c_id in enumerate(_order):") == 1
    assert "elif not float(c_id).is_integer():" in source
    assert "if _order is None:" not in source
    assert "_capture_graphed_callables" not in source
    assert "schedule_iterator" not in source
