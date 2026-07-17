"""C15 GPU tests for replay stream and event control (TE #2435)."""

import copy

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _module():
    return torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.GELU()
    ).cuda()


@cuda_only
def test_side_stream_forward_and_backward_match_default_replay():
    torch.manual_seed(1234)
    module = _module()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module, (sample.detach().clone().requires_grad_(True),)
    )
    reference_graphed = make_graphed_callables(
        reference, (sample.detach().clone().requires_grad_(True),)
    )

    replay_stream = torch.cuda.Stream()
    torch.manual_seed(7)
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    reference_value = value.detach().clone().requires_grad_(True)
    output = graphed(value, cuda_graph_stream=replay_stream)
    reference_output = reference_graphed(reference_value)
    output.backward(torch.ones_like(output))
    reference_output.backward(torch.ones_like(reference_output))
    assert torch.equal(output, reference_output)
    assert torch.equal(value.grad, reference_value.grad)
    for parameter, reference_parameter in zip(
        module.parameters(), reference.parameters()
    ):
        assert torch.equal(parameter.grad, reference_parameter.grad)


@cuda_only
def test_side_stream_preserves_explicit_generator_sequence():
    class GeneratorNoise(torch.nn.Module):
        def __init__(self, generator):
            super().__init__()
            self.generator = generator

        def forward(self, value):
            noise = torch.rand(
                value.shape,
                dtype=value.dtype,
                device=value.device,
                generator=self.generator,
            )
            return value * noise

    generator = torch.Generator(device="cuda").manual_seed(2718)
    initial_state = generator.get_state().clone()
    graphed = make_graphed_callables(
        GeneratorNoise(generator).cuda(),
        (torch.ones(4, 16, device="cuda", requires_grad=True),),
        extra_generators=(generator,),
    )
    assert torch.equal(generator.get_state(), initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    eager_module = GeneratorNoise(eager_generator).cuda()
    replay_stream = torch.cuda.Stream()
    for replay_idx in range(2):
        value = torch.full(
            (4, 16), replay_idx + 1.0, device="cuda", requires_grad=True
        )
        eager_value = value.detach().clone().requires_grad_(True)
        output = graphed(value, cuda_graph_stream=replay_stream)
        eager_output = eager_module(eager_value)
        grad_output = torch.ones_like(output)
        output.backward(grad_output)
        eager_output.backward(grad_output)
        assert torch.equal(output, eager_output)
        assert torch.equal(value.grad, eager_value.grad)

    assert torch.equal(generator.get_state(), eager_generator.get_state())


@cuda_only
def test_user_event_synchronizes_forward_and_backward_replay():
    replay_event = torch.cuda.Event(external=True)

    class RecordReplayEvent(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            output = value.square()
            replay_event.record()
            return output

        @staticmethod
        def backward(ctx, grad_output):
            (value,) = ctx.saved_tensors
            grad_input = 2 * value * grad_output
            replay_event.record()
            return grad_input

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value):
            return RecordReplayEvent.apply(self.linear(value))

    torch.manual_seed(1234)
    module = Module().cuda()
    eager_linear = copy.deepcopy(module.linear)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))

    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    eager_value = value.detach().clone().requires_grad_(True)
    replay_stream = torch.cuda.Stream()
    output = graphed(
        value,
        cuda_graph_stream=replay_stream,
        cuda_graph_event=replay_event,
    )
    eager_output = eager_linear(eager_value).square()
    output.sum().backward()
    eager_output.sum().backward()

    assert torch.equal(output, eager_output)
    assert torch.equal(value.grad, eager_value.grad)
    for parameter, eager_parameter in zip(
        module.parameters(), eager_linear.parameters()
    ):
        assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_stream_replay_composes_with_order_and_buffer_reuse():
    torch.manual_seed(1234)
    module = _module()
    eager_module = copy.deepcopy(module)
    sample_args = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    graphed = make_graphed_callables(
        (module,),
        sample_args,
        _order=[1, -1, 1, -1],
        _reuse_graph_input_output_buffers=True,
    )

    for invocation in graphed:
        value = torch.randn(4, 16, device="cuda", requires_grad=True)
        eager_value = value.detach().clone().requires_grad_(True)
        output = invocation(value, cuda_graph_stream=torch.cuda.Stream())
        eager_output = eager_module(eager_value)
        output.sum().backward()
        eager_output.sum().backward()
        assert torch.equal(output, eager_output)
        assert torch.equal(value.grad, eager_value.grad)

    for parameter, eager_parameter in zip(
        module.parameters(), eager_module.parameters()
    ):
        assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_reserved_replay_kwargs_bypass_unsampled_kwarg_guard():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    replay_value = torch.randn(4, 16, device="cuda", requires_grad=True)

    graphed(replay_value, cuda_graph_stream=torch.cuda.Stream())
    graphed(replay_value, cuda_graph_event=torch.cuda.Event())
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        graphed(replay_value, typo=object())
