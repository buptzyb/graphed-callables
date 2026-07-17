"""C12 GPU tests for real multi-chunk, multi-microbatch schedules."""

import copy
import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDER_2X2 = [1, 2, 1, 2, -2, -1, -2, -1]


def _chunk(seed: int, training: bool = True):
    torch.manual_seed(seed)
    module = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU()).cuda()
    return module.train(training)


def _samples(count: int, requires_grad: bool = True):
    return tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=requires_grad),) for _ in range(count)
    )


@cuda_only
def test_two_warmups_and_capture_each_follow_complete_schedule():
    modules = (_chunk(1), _chunk(2))
    events = []

    def hook(kind, chunk, expected):
        def record(original_callable):
            assert original_callable is expected
            events.append(f"{kind}:{chunk}")

        return record

    hook_kinds = (
        "forward_pre_hooks",
        "forward_hooks",
        "backward_pre_hooks",
        "backward_hooks",
    )
    capture_hooks = [
        {kind: {"hook": hook(kind, chunk, module)} for kind in hook_kinds}
        for chunk, module in enumerate(modules, start=1)
    ]
    graphed = make_graphed_callables(
        modules,
        _samples(4),
        num_warmup_iters=2,
        capture_time_hooks=capture_hooks,
        pre_warmup_hook=lambda: events.append("pre_warmup"),
        post_warmup_hook=lambda: events.append("post_warmup"),
        _order=ORDER_2X2,
    )

    def pair(kind, chunk):
        return [f"{kind}_pre_hooks:{chunk}", f"{kind}_hooks:{chunk}"]

    one_schedule = []
    for chunk in (1, 2, 1, 2):
        one_schedule.extend(pair("forward", chunk))
    for chunk in (2, 1, 2, 1):
        one_schedule.extend(pair("backward", chunk))

    assert events == ["pre_warmup", *one_schedule, *one_schedule, "post_warmup", *one_schedule]

    before_replay = list(events)
    first_hidden = graphed[0](torch.randn(4, 16, device="cuda", requires_grad=True))
    first_output = graphed[2](first_hidden)
    first_output.backward(torch.ones_like(first_output))
    assert events == before_replay


@cuda_only
def test_ordered_warmup_releases_outputs_after_matching_backward():
    """Each scheduled backward releases its forward output before reuse."""

    class OutputLifetimeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.previous_output = None

        def forward(self, value):
            is_warmup = not torch.cuda.is_current_stream_capturing()
            if is_warmup and self.previous_output is not None:
                assert self.previous_output() is None
            output = value * 2
            if is_warmup:
                self.previous_output = weakref.ref(output)
            return output

    module = OutputLifetimeModule().cuda()
    samples = tuple(
        (torch.ones(4, 8, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    make_graphed_callables(
        (module,),
        samples,
        num_warmup_iters=2,
        _order=[1, -1, 1, -1],
        _num_layers_per_chunk=[1],
    )

    assert module.previous_output is not None
    assert module.previous_output() is None


@cuda_only
def test_interleaved_recompute_pipeline_matches_eager():
    class Checkpointed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value):
            return checkpoint(
                lambda tensor: torch.nn.functional.gelu(self.linear(tensor)),
                value,
                use_reentrant=True,
                preserve_rng_state=False,
            )

    torch.manual_seed(1234)
    first, second = Checkpointed().cuda(), _chunk(99)
    eager_first, eager_second = copy.deepcopy(first), copy.deepcopy(second)
    original_forwards = (first.forward.__func__, second.forward.__func__)
    graphed = make_graphed_callables((first, second), _samples(4), _order=ORDER_2X2)

    assert len(graphed) == 4
    assert first.forward.__func__ is original_forwards[0]
    assert second.forward.__func__ is original_forwards[1]

    torch.manual_seed(7)
    inputs = [torch.randn(4, 16, device="cuda", requires_grad=True) for _ in range(2)]
    eager_inputs = [value.detach().clone().requires_grad_(True) for value in inputs]
    first_output_0 = graphed[0](inputs[0])
    output_0 = graphed[2](first_output_0)
    first_output_1 = graphed[1](inputs[1])
    output_1 = graphed[3](first_output_1)
    outputs = (output_0, output_1)
    outputs[0].backward(torch.full_like(outputs[0], 0.5))
    outputs[1].backward(torch.full_like(outputs[1], 0.25))

    eager_outputs = tuple(eager_second(eager_first(value)) for value in eager_inputs)
    eager_outputs[0].backward(torch.full_like(eager_outputs[0], 0.5))
    eager_outputs[1].backward(torch.full_like(eager_outputs[1], 0.25))

    for output, eager_output in zip(outputs, eager_outputs):
        assert torch.equal(output, eager_output)
    for value, eager_value in zip(inputs, eager_inputs):
        assert torch.equal(value.grad, eager_value.grad)
    for module, eager_module in (
        (first, eager_first),
        (second, eager_second),
    ):
        for parameter, eager_parameter in zip(module.parameters(), eager_module.parameters()):
            assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_true_1f1b_schedule_advances_indices_independently():
    order = [1, 2, -1, 1, -2, 2, -1, -2]
    modules = (_chunk(1), _chunk(2))
    eager_modules = tuple(copy.deepcopy(module) for module in modules)
    graphed = make_graphed_callables(modules, _samples(4), _order=order)

    torch.manual_seed(7)
    inputs = [torch.randn(4, 16, device="cuda", requires_grad=True) for _ in range(4)]
    eager_inputs = [value.detach().clone().requires_grad_(True) for value in inputs]

    output_00 = graphed[0](inputs[0])
    output_10 = graphed[2](inputs[1])
    output_00.backward(torch.full_like(output_00, 0.5))
    output_01 = graphed[1](inputs[2])
    output_10.backward(torch.full_like(output_10, 0.5))
    output_11 = graphed[3](inputs[3])
    output_01.backward(torch.full_like(output_01, 0.25))
    output_11.backward(torch.full_like(output_11, 0.25))

    eager_outputs = (
        eager_modules[0](eager_inputs[0]),
        eager_modules[1](eager_inputs[1]),
        eager_modules[0](eager_inputs[2]),
        eager_modules[1](eager_inputs[3]),
    )
    for output, grad_value in zip(eager_outputs, (0.5, 0.5, 0.25, 0.25)):
        output.backward(torch.full_like(output, grad_value))

    for output, eager_output in zip((output_00, output_10, output_01, output_11), eager_outputs):
        assert torch.equal(output, eager_output)
    for value, eager_value in zip(inputs, eager_inputs):
        assert torch.equal(value.grad, eager_value.grad)


@cuda_only
def test_uneven_chunks_follow_chunk_major_layout():
    layers = tuple(_chunk(seed) for seed in (1, 2, 3))
    eager_layers = tuple(copy.deepcopy(layer) for layer in layers)
    graphed = make_graphed_callables(
        layers,
        _samples(3),
        _order=[1, 2, -2, -1],
        _num_layers_per_chunk=[2, 1],
    )

    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    eager_value = value.detach().clone().requires_grad_(True)
    output = graphed[2](graphed[1](graphed[0](value)))
    eager_output = eager_layers[2](eager_layers[1](eager_layers[0](eager_value)))
    output.backward(torch.ones_like(output))
    eager_output.backward(torch.ones_like(eager_output))
    assert torch.equal(output, eager_output)
    assert torch.equal(value.grad, eager_value.grad)


@cuda_only
def test_sample_kwargs_under_order_match_eager():
    class Scaled(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value, scale):
            return self.linear(value) * scale

    torch.manual_seed(1234)
    modules = (Scaled().cuda(), Scaled().cuda())
    eager_modules = tuple(copy.deepcopy(module) for module in modules)
    sample_kwargs = tuple(
        {"scale": torch.randn(4, 16, device="cuda", requires_grad=True)} for _ in range(4)
    )
    graphed = make_graphed_callables(
        modules,
        _samples(4),
        sample_kwargs=sample_kwargs,
        _order=ORDER_2X2,
    )

    values = [torch.randn(4, 16, device="cuda", requires_grad=True) for _ in range(2)]
    scales = [torch.randn(4, 16, device="cuda", requires_grad=True) for _ in range(4)]
    eager_values = [value.detach().clone().requires_grad_(True) for value in values]
    eager_scales = [scale.detach().clone().requires_grad_(True) for scale in scales]

    hidden_0 = graphed[0](values[0], scale=scales[0])
    output_0 = graphed[2](hidden_0, scale=scales[2])
    hidden_1 = graphed[1](values[1], scale=scales[1])
    output_1 = graphed[3](hidden_1, scale=scales[3])
    outputs = (output_0, output_1)
    for output in outputs:
        output.backward(torch.ones_like(output))

    eager_outputs = (
        eager_modules[1](
            eager_modules[0](eager_values[0], scale=eager_scales[0]),
            scale=eager_scales[2],
        ),
        eager_modules[1](
            eager_modules[0](eager_values[1], scale=eager_scales[1]),
            scale=eager_scales[3],
        ),
    )
    for output in eager_outputs:
        output.backward(torch.ones_like(output))

    for output, eager_output in zip(outputs, eager_outputs):
        assert torch.equal(output, eager_output)
    for tensor, eager_tensor in zip(values + scales, eager_values + eager_scales):
        assert torch.equal(tensor.grad, eager_tensor.grad)


@cuda_only
def test_zero_warmup_under_order_after_caller_initialization():
    modules = (_chunk(1), _chunk(2))
    samples = _samples(2)
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for module, sample in zip(modules, samples):
            output = module(*sample)
            output.backward(torch.ones_like(output))
            for parameter in module.parameters():
                parameter.grad = None
    torch.cuda.synchronize()

    graphed = make_graphed_callables(
        modules,
        samples,
        num_warmup_iters=0,
        _order=[1, 2, -2, -1],
    )
    outputs = tuple(
        graph(torch.randn(4, 16, device="cuda", requires_grad=True)) for graph in graphed
    )
    outputs[1].backward(torch.ones_like(outputs[1]))
    outputs[0].backward(torch.ones_like(outputs[0]))


@cuda_only
def test_inference_capture_under_order_matches_eager():
    modules = (_chunk(1, training=False), _chunk(2, training=False))
    eager_modules = tuple(copy.deepcopy(module) for module in modules)
    graphed = make_graphed_callables(
        modules,
        _samples(2, requires_grad=False),
        _order=[1, 2, -2, -1],
    )
    values = [torch.randn(4, 16, device="cuda") for _ in range(2)]
    with torch.no_grad():
        outputs = tuple(graph(value) for graph, value in zip(graphed, values))
        eager_outputs = tuple(module(value) for module, value in zip(eager_modules, values))
    for output, eager_output in zip(outputs, eager_outputs):
        assert torch.equal(output, eager_output)


@cuda_only
def test_none_outputs_and_unused_parameters_under_order():
    class OptionalOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(16, 16)
            self.unused = torch.nn.Parameter(torch.ones(16))

        def forward(self, value):
            output = self.used(value)
            return {"main": output, "aux": (None, output.sum())}

    modules = (OptionalOutput().cuda(), OptionalOutput().cuda())
    graphed = make_graphed_callables(modules, _samples(2), _order=[1, 2, -2, -1])
    outputs = tuple(
        graph(torch.randn(4, 16, device="cuda", requires_grad=True)) for graph in graphed
    )
    for output in reversed(outputs):
        assert output["aux"][0] is None
        torch.autograd.backward(
            (output["main"], output["aux"][1]),
            (
                torch.ones_like(output["main"]),
                torch.ones_like(output["aux"][1]),
            ),
        )
    assert all(module.unused.grad is None for module in modules)


@cuda_only
def test_retain_graph_policy_reaches_every_ordered_capture(monkeypatch):
    seen = []
    real_backward = torch.autograd.backward

    def spy(*args, **kwargs):
        seen.append(kwargs.get("retain_graph"))
        return real_backward(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "backward", spy)
    make_graphed_callables(
        (_chunk(1), _chunk(2)),
        _samples(2),
        num_warmup_iters=1,
        retain_graph_in_backward=True,
        _order=[1, 2, -2, -1],
    )
    assert seen == [None, None, True, True]


@cuda_only
def test_backward_before_forward_is_rejected():
    with pytest.raises(RuntimeError, match="backward before its forward"):
        make_graphed_callables((_chunk(1),), _samples(1), _order=[-1, 1])


@cuda_only
def test_multi_invocation_schedule_preserves_explicit_generator_sequence(monkeypatch):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(7890)
    initial_state = generator.get_state().clone()
    registrations = []
    real_register = graph_module._register_extra_generators

    def record_registration(generators, *graph_groups):
        registrations.append((tuple(generators), tuple(len(group) for group in graph_groups)))
        real_register(generators, *graph_groups)

    monkeypatch.setattr(
        graph_module,
        "_register_extra_generators",
        record_registration,
    )

    class RandomScale(torch.nn.Module):
        def __init__(self, rng):
            super().__init__()
            self.rng = rng

        def forward(self, value):
            random = torch.rand(
                value.shape,
                dtype=value.dtype,
                device=value.device,
                generator=self.rng,
            )
            return value * random

    modules = (RandomScale(generator).cuda(), RandomScale(generator).cuda())
    graphed = make_graphed_callables(
        modules,
        _samples(4),
        _order=ORDER_2X2,
        extra_generators=(generator,),
    )
    assert registrations == [((generator,), (4, 4, 4))]
    assert torch.equal(generator.get_state(), initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    eager_modules = (
        RandomScale(eager_generator).cuda(),
        RandomScale(eager_generator).cuda(),
    )
    inputs = [
        torch.randn(4, 16, device="cuda", requires_grad=True)
        for _ in range(2)
    ]
    eager_inputs = [value.detach().clone().requires_grad_(True) for value in inputs]

    hidden_0 = graphed[0](inputs[0])
    output_0 = graphed[2](hidden_0)
    hidden_1 = graphed[1](inputs[1])
    output_1 = graphed[3](hidden_1)
    outputs = (output_0.clone(), output_1.clone())
    for output in outputs:
        output.sum().backward()

    eager_outputs = (
        eager_modules[1](eager_modules[0](eager_inputs[0])),
        eager_modules[1](eager_modules[0](eager_inputs[1])),
    )
    for output in eager_outputs:
        output.sum().backward()

    for output, eager_output in zip(outputs, eager_outputs):
        assert torch.equal(output, eager_output)
    for value, eager_value in zip(inputs, eager_inputs):
        assert torch.equal(value.grad, eager_value.grad)
    assert torch.equal(generator.get_state(), eager_generator.get_state())
