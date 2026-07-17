"""C11 GPU tests for real multi-chunk, multi-microbatch schedules."""

import copy

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDER_2X2 = [1, 2, 1, 2, -2, -1, -2, -1]


def _chunk(seed, training=True):
    torch.manual_seed(seed)
    module = torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.GELU()
    ).cuda()
    return module.train(training)


def _samples(count, requires_grad=True):
    return tuple(
        (
            torch.randn(
                4, 16, device="cuda", requires_grad=requires_grad
            ),
        )
        for _ in range(count)
    )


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
    graphed = make_graphed_callables(
        (first, second), _samples(4), _order=ORDER_2X2
    )

    assert len(graphed) == 4
    assert first.forward.__func__ is original_forwards[0]
    assert second.forward.__func__ is original_forwards[1]

    torch.manual_seed(7)
    inputs = [
        torch.randn(4, 16, device="cuda", requires_grad=True)
        for _ in range(2)
    ]
    eager_inputs = [
        value.detach().clone().requires_grad_(True) for value in inputs
    ]
    first_output_0 = graphed[0](inputs[0])
    output_0 = graphed[2](first_output_0)
    first_output_1 = graphed[1](inputs[1])
    output_1 = graphed[3](first_output_1)
    outputs = (output_0, output_1)
    outputs[0].backward(torch.full_like(outputs[0], 0.5))
    outputs[1].backward(torch.full_like(outputs[1], 0.25))

    eager_outputs = tuple(
        eager_second(eager_first(value)) for value in eager_inputs
    )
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
        for parameter, eager_parameter in zip(
            module.parameters(), eager_module.parameters()
        ):
            assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_true_1f1b_schedule_advances_indices_independently():
    order = [1, 2, -1, 1, -2, 2, -1, -2]
    modules = (_chunk(1), _chunk(2))
    eager_modules = tuple(copy.deepcopy(module) for module in modules)
    graphed = make_graphed_callables(modules, _samples(4), _order=order)

    torch.manual_seed(7)
    inputs = [
        torch.randn(4, 16, device="cuda", requires_grad=True)
        for _ in range(4)
    ]
    eager_inputs = [
        value.detach().clone().requires_grad_(True) for value in inputs
    ]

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

    for output, eager_output in zip(
        (output_00, output_10, output_01, output_11), eager_outputs
    ):
        assert torch.equal(output, eager_output)
    for value, eager_value in zip(inputs, eager_inputs):
        assert torch.equal(value.grad, eager_value.grad)
    for module, eager_module in zip(modules, eager_modules):
        for parameter, eager_parameter in zip(
            module.parameters(), eager_module.parameters()
        ):
            assert torch.equal(parameter.grad, eager_parameter.grad)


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
    for layer, eager_layer in zip(layers, eager_layers):
        for parameter, eager_parameter in zip(
            layer.parameters(), eager_layer.parameters()
        ):
            assert torch.equal(parameter.grad, eager_parameter.grad)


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
        {"scale": torch.randn(4, 16, device="cuda", requires_grad=True)}
        for _ in range(4)
    )
    graphed = make_graphed_callables(
        modules,
        _samples(4),
        sample_kwargs=sample_kwargs,
        _order=ORDER_2X2,
    )

    values = [
        torch.randn(4, 16, device="cuda", requires_grad=True)
        for _ in range(2)
    ]
    scales = [
        torch.randn(4, 16, device="cuda", requires_grad=True)
        for _ in range(4)
    ]
    eager_values = [
        value.detach().clone().requires_grad_(True) for value in values
    ]
    eager_scales = [
        scale.detach().clone().requires_grad_(True) for scale in scales
    ]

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
    for tensor, eager_tensor in zip(
        values + scales, eager_values + eager_scales
    ):
        assert torch.equal(tensor.grad, eager_tensor.grad)


@cuda_only
def test_capture_hooks_and_global_warmup_hooks_under_order():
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
        {
            kind: {"hook": hook(kind, chunk, module)}
            for kind in hook_kinds
        }
        for chunk, module in enumerate(modules, start=1)
    ]
    make_graphed_callables(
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

    one_iteration = []
    for chunk in (1, 2, 1, 2):
        one_iteration.extend(pair("forward", chunk))
    for chunk in (2, 1, 2, 1):
        one_iteration.extend(pair("backward", chunk))

    assert events.count("pre_warmup") == 1
    assert events.count("post_warmup") == 1
    warmup_start = events.index("pre_warmup") + 1
    warmup_end = events.index("post_warmup")
    assert events[warmup_start:warmup_end] == one_iteration * 2


@cuda_only
def test_parameter_gradient_clones_survive_later_ordered_replays():
    modules = (_chunk(1), _chunk(2))
    graphed = make_graphed_callables(
        modules, _samples(4), _order=ORDER_2X2
    )

    def step(grad_value):
        first_hidden = graphed[0](
            torch.randn(4, 16, device="cuda", requires_grad=True)
        )
        first_output = graphed[2](first_hidden)
        second_hidden = graphed[1](
            torch.randn(4, 16, device="cuda", requires_grad=True)
        )
        second_output = graphed[3](second_hidden)
        first_output.backward(torch.full_like(first_output, grad_value))
        second_output.backward(torch.full_like(second_output, grad_value))
        gradients = [
            parameter.grad
            for module in modules
            for parameter in module.parameters()
        ]
        for module in modules:
            for parameter in module.parameters():
                parameter.grad = None
        return gradients

    first_gradients = step(0.5)
    snapshots = [gradient.clone() for gradient in first_gradients]
    step(2.0)
    for gradient, snapshot in zip(first_gradients, snapshots):
        assert torch.equal(gradient, snapshot)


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
        graph(torch.randn(4, 16, device="cuda", requires_grad=True))
        for graph in graphed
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
        eager_outputs = tuple(
            module(value) for module, value in zip(eager_modules, values)
        )
    for output, eager_output in zip(outputs, eager_outputs):
        assert torch.equal(output, eager_output)


@cuda_only
def test_none_outputs_under_order_match_eager():
    class OptionalOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value):
            output = self.linear(value)
            return {"main": output, "aux": (None, output.sum())}

    modules = (OptionalOutput().cuda(), OptionalOutput().cuda())
    eager_modules = tuple(copy.deepcopy(module) for module in modules)
    graphed = make_graphed_callables(
        modules, _samples(2), _order=[1, 2, -2, -1]
    )
    values = [
        torch.randn(4, 16, device="cuda", requires_grad=True)
        for _ in range(2)
    ]
    eager_values = [
        value.detach().clone().requires_grad_(True) for value in values
    ]
    outputs = tuple(graph(value) for graph, value in zip(graphed, values))
    eager_outputs = tuple(
        module(value) for module, value in zip(eager_modules, eager_values)
    )
    for output, eager_output in zip(outputs, eager_outputs):
        assert output["aux"][0] is None
        assert torch.equal(output["main"], eager_output["main"])
        assert torch.equal(output["aux"][1], eager_output["aux"][1])
    for output in reversed(outputs):
        torch.autograd.backward(
            (output["main"], output["aux"][1]),
            (
                torch.ones_like(output["main"]),
                torch.ones_like(output["aux"][1]),
            ),
        )
    for output in reversed(eager_outputs):
        torch.autograd.backward(
            (output["main"], output["aux"][1]),
            (
                torch.ones_like(output["main"]),
                torch.ones_like(output["aux"][1]),
            ),
        )
    for value, eager_value in zip(values, eager_values):
        assert torch.equal(value.grad, eager_value.grad)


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
    with pytest.raises(ValueError, match="scheduled before its forward"):
        make_graphed_callables(
            (_chunk(1),), _samples(1), _order=[-1, 1]
        )
