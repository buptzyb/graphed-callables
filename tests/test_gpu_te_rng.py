"""B3 GPU tests for TE 2.19 graph-safe RNG handling."""

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _te_rng_runtime_or_skip():
    from graphed_callables._te import require_te_rng

    try:
        runtime = require_te_rng("B3 official TE RNG tests")
    except RuntimeError as error:
        pytest.skip(str(error))
    return runtime


def _fresh_tracker(runtime):
    runtime.set_all_rng_states({})
    torch.cuda.manual_seed(1234)
    tracker = runtime.CudaRNGStatesTracker()
    tracker.add("model-parallel-rng", 2345)
    tracker.add("expert-parallel-rng", 3456)
    return tracker


class _RandomModule(torch.nn.Module):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    def forward(self, value):
        default = torch.nn.functional.dropout(value, p=0.25, training=True)
        with self.tracker.fork("model-parallel-rng"):
            model_parallel = torch.nn.functional.dropout(
                value, p=0.5, training=True
            )
        with self.tracker.fork("expert-parallel-rng"):
            expert_parallel = torch.rand_like(value)
        return default + model_parallel + expert_parallel


def _run_random_workload(helper, **helper_kwargs):
    runtime = _te_rng_runtime_or_skip()
    tracker = _fresh_tracker(runtime)
    module = _RandomModule(tracker).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    graphed = None
    try:
        if helper is None:
            output = module(sample)
        else:
            graphed = helper(module, (sample,), **helper_kwargs)
            replay_input = torch.ones_like(sample, requires_grad=True)
            output = graphed(replay_input)
            sample = replay_input
        output.sum().backward()
        torch.cuda.synchronize()
        return output.detach().clone(), sample.grad.detach().clone()
    finally:
        if graphed is not None:
            graphed.reset()
        runtime.set_all_rng_states({})


@cuda_only
def test_random_outputs_and_gradients_match_eager_and_te_native_helper():
    _te_rng_runtime_or_skip()
    import transformer_engine.pytorch as te

    eager = _run_random_workload(None)
    native = _run_random_workload(te.make_graphed_callables, enabled=False)
    ours = _run_random_workload(make_graphed_callables)
    for eager_value, native_value, ours_value in zip(eager, native, ours):
        assert torch.equal(native_value, eager_value)
        assert torch.equal(ours_value, eager_value)


@cuda_only
def test_capture_restores_default_and_all_named_generator_states():
    runtime = _te_rng_runtime_or_skip()
    if not runtime.graph_safe_rng_available():
        pytest.skip("TE graph-safe RNG APIs are unavailable")
    tracker = _fresh_tracker(runtime)
    generators = (
        torch.cuda.default_generators[torch.cuda.current_device()],
        *runtime.get_all_rng_states().values(),
    )
    before = tuple(generator.get_state().clone() for generator in generators)
    module = _RandomModule(tracker).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    try:
        after = tuple(generator.get_state() for generator in generators)
        assert len(after) == len(before) == 3
        assert all(
            torch.equal(actual, expected) for actual, expected in zip(after, before)
        )
    finally:
        graphed.reset()
        runtime.set_all_rng_states({})


@cuda_only
def test_capture_failure_restores_default_and_all_named_generator_states(monkeypatch):
    runtime = _te_rng_runtime_or_skip()
    if not runtime.graph_safe_rng_available():
        pytest.skip("TE graph-safe RNG APIs are unavailable")
    _fresh_tracker(runtime)
    generators = (
        torch.cuda.default_generators[torch.cuda.current_device()],
        *runtime.get_all_rng_states().values(),
    )
    before = tuple(generator.get_state().clone() for generator in generators)

    def fail_after_advancing_rng(registered_generators, *_graph_groups):
        assert registered_generators == generators[1:]
        for generator in generators:
            generator.manual_seed(9876)
        raise RuntimeError("synthetic capture failure")

    monkeypatch.setattr(
        graph_module, "_register_extra_generators", fail_after_advancing_rng
    )
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    try:
        with pytest.raises(RuntimeError, match="synthetic capture failure"):
            make_graphed_callables(module, (sample,))
        after = tuple(generator.get_state() for generator in generators)
        assert all(
            torch.equal(actual, expected) for actual, expected in zip(after, before)
        )
    finally:
        runtime.set_all_rng_states({})


@cuda_only
def test_forward_backward_and_wgrad_graphs_receive_same_named_states(monkeypatch):
    runtime = _te_rng_runtime_or_skip()
    if not runtime.graph_safe_rng_available():
        pytest.skip("TE graph-safe RNG APIs are unavailable")
    _fresh_tracker(runtime)
    expected_states = tuple(runtime.get_all_rng_states().values())
    captured = {}
    register = graph_module._register_extra_generators

    def record(generators, *graph_groups):
        captured["groups"] = graph_groups
        captured["states"] = generators
        register(generators, *graph_groups)

    monkeypatch.setattr(graph_module, "_register_extra_generators", record)
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module,
        (sample,),
        extra_generators=(expected_states[0],),
    )
    try:
        assert len(captured["groups"]) == 3
        assert all(len(group) == 1 for group in captured["groups"])
        # The explicitly supplied first tracker generator is registered once.
        assert captured["states"] == expected_states
    finally:
        graphed.reset()
        runtime.set_all_rng_states({})


@cuda_only
def test_unavailable_graph_safe_tracker_falls_back_to_torch_cuda_rng(monkeypatch):
    runtime = _te_rng_runtime_or_skip()
    runtime.set_all_rng_states({})
    monkeypatch.setattr(runtime, "graph_safe_rng_available", lambda: False)
    captured_states = []
    register = graph_module._register_extra_generators

    def record(generators, *graph_groups):
        captured_states.append(generators)
        register(generators, *graph_groups)

    monkeypatch.setattr(graph_module, "_register_extra_generators", record)
    torch.cuda.manual_seed(4567)
    default_before = torch.cuda.get_rng_state().clone()
    explicit = torch.Generator(device="cuda")
    explicit.manual_seed(7654)
    explicit_before = explicit.get_state().clone()
    module = torch.nn.Dropout(p=0.5).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module, (sample,), extra_generators=(explicit,)
    )
    try:
        assert torch.equal(torch.cuda.get_rng_state(), default_before)
        assert torch.equal(explicit.get_state(), explicit_before)
        assert captured_states == [(explicit,)]
    finally:
        graphed.reset()
        runtime.set_all_rng_states({})


@cuda_only
def test_fallback_capture_failure_restores_torch_cuda_rng(monkeypatch):
    runtime = _te_rng_runtime_or_skip()
    runtime.set_all_rng_states({})
    monkeypatch.setattr(runtime, "graph_safe_rng_available", lambda: False)
    torch.cuda.manual_seed(5678)
    default = torch.cuda.default_generators[torch.cuda.current_device()]
    default_before = default.get_state().clone()
    explicit = torch.Generator(device="cuda")
    explicit.manual_seed(6789)
    explicit_before = explicit.get_state().clone()

    def fail_after_advancing_rng(registered_generators, *_graph_groups):
        assert registered_generators == (explicit,)
        default.manual_seed(9876)
        explicit.manual_seed(8765)
        raise RuntimeError("synthetic fallback capture failure")

    monkeypatch.setattr(
        graph_module, "_register_extra_generators", fail_after_advancing_rng
    )
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    try:
        with pytest.raises(RuntimeError, match="synthetic fallback capture failure"):
            make_graphed_callables(
                module,
                (sample,),
                extra_generators=(explicit,),
            )
        assert torch.equal(default.get_state(), default_before)
        assert torch.equal(explicit.get_state(), explicit_before)
    finally:
        runtime.set_all_rng_states({})


@cuda_only
def test_bare_user_generator_is_not_discovered_by_te_integration(monkeypatch):
    runtime = _te_rng_runtime_or_skip()
    runtime.set_all_rng_states({})
    naked_generator = torch.Generator(device="cuda")
    captured_states = []
    register = graph_module._register_extra_generators

    def record(generators, *graph_groups):
        captured_states.append(generators)
        register(generators, *graph_groups)

    monkeypatch.setattr(graph_module, "_register_extra_generators", record)
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    try:
        assert naked_generator not in captured_states[0]
        assert captured_states == [()]
    finally:
        graphed.reset()
        runtime.set_all_rng_states({})
