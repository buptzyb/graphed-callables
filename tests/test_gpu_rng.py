"""C6 CUDA tests for default and explicit generator handling."""

import gc

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _random_scale(generator):
    def scale(value):
        random = torch.rand(
            value.shape,
            dtype=value.dtype,
            device=value.device,
            generator=generator,
        )
        return value * random

    return scale


@cuda_only
def test_default_generator_state_is_restored_after_graph_construction():
    torch.cuda.manual_seed(1234)
    before = torch.cuda.get_rng_state().clone()
    module = torch.nn.Dropout(p=0.5).cuda()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    make_graphed_callables(module, (sample,))
    assert torch.equal(torch.cuda.get_rng_state(), before)


@cuda_only
@pytest.mark.parametrize("container", (list, tuple))
def test_explicit_generator_replay_matches_eager_and_advances(container):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(2345)
    initial_state = generator.get_state().clone()
    sample = torch.ones(16, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        _random_scale(generator),
        (sample,),
        extra_generators=container((generator,)),
    )
    assert torch.equal(generator.get_state(), initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    eager = _random_scale(eager_generator)
    first_expected = eager(torch.ones_like(sample))
    second_expected = eager(torch.ones_like(sample))
    first_actual = graphed(torch.ones_like(sample)).clone()
    second_actual = graphed(torch.ones_like(sample)).clone()
    assert torch.equal(first_actual, first_expected)
    assert torch.equal(second_actual, second_expected)
    assert not torch.equal(first_actual, second_actual)


@cuda_only
def test_duplicate_and_default_generators_are_not_registered_twice(monkeypatch):
    default = torch.cuda.default_generators[torch.cuda.current_device()]
    extra = torch.Generator(device="cuda")
    recorded = []
    register = graph_module._register_extra_generators

    def record(generators, *graph_groups):
        recorded.append(tuple(generators))
        register(generators, *graph_groups)

    monkeypatch.setattr(graph_module, "_register_extra_generators", record)
    sample = torch.ones(8, 8, device="cuda", requires_grad=True)
    make_graphed_callables(
        torch.nn.Linear(8, 8).cuda(),
        (sample,),
        extra_generators=[default, extra, extra],
    )
    assert recorded == [(extra,)]


@cuda_only
def test_capture_failure_restores_default_and_explicit_generator_states():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3456)
    torch.cuda.manual_seed(4567)
    generator_before = generator.get_state().clone()
    default_before = torch.cuda.get_rng_state().clone()

    def fail_after_random(value):
        torch.rand(
            value.shape,
            device=value.device,
            generator=generator,
        )
        raise RuntimeError("synthetic RNG failure")

    sample = torch.ones(8, 8, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="synthetic RNG failure"):
        make_graphed_callables(
            fail_after_random,
            (sample,),
            num_warmup_iters=1,
            extra_generators=(generator,),
        )
    assert torch.equal(generator.get_state(), generator_before)
    assert torch.equal(torch.cuda.get_rng_state(), default_before)
    assert graph_module.is_graph_capturing() is False


@cuda_only
def test_captured_graph_retains_generator_state_without_external_reference():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(5678)
    random_callable = _random_scale(generator)
    sample = torch.ones(8, 8, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        random_callable,
        (sample,),
        extra_generators=(generator,),
    )
    del random_callable, generator
    gc.collect()
    output = graphed(torch.ones_like(sample))
    assert output.shape == sample.shape
    assert torch.isfinite(output).all()
