"""C11 GPU tests for recompute harvesting, None outputs, and unused inputs."""

import copy

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _CheckpointedModule(torch.nn.Module):
    def __init__(self, use_reentrant):
        super().__init__()
        self.use_reentrant = use_reentrant
        self.first = torch.nn.Linear(16, 16)
        self.second = torch.nn.Linear(16, 16)

    def forward(self, value):
        hidden = checkpoint(
            lambda tensor: torch.nn.functional.gelu(self.first(tensor)),
            value,
            use_reentrant=self.use_reentrant,
            preserve_rng_state=False,
        )
        return self.second(hidden)


@cuda_only
@pytest.mark.parametrize("use_reentrant", (False, True))
def test_checkpointed_module_matches_eager(use_reentrant):
    torch.manual_seed(1234)
    module = _CheckpointedModule(use_reentrant).cuda()
    eager_module = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))

    torch.manual_seed(7)
    graphed_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    eager_input = graphed_input.detach().clone().requires_grad_(True)
    graphed_output = graphed(graphed_input)
    eager_output = eager_module(eager_input)
    assert torch.equal(graphed_output, eager_output)

    graphed_output.backward(torch.ones_like(graphed_output))
    eager_output.backward(torch.ones_like(eager_output))
    assert torch.equal(graphed_input.grad, eager_input.grad)
    for parameter, eager_parameter in zip(
        module.parameters(), eager_module.parameters()
    ):
        assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_checkpointed_module_accepts_sample_kwargs():
    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value, scale):
            hidden = checkpoint(
                self.linear,
                value,
                use_reentrant=True,
                preserve_rng_state=False,
            )
            return hidden * scale

    module = Module().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module,
        (sample,),
        sample_kwargs={"scale": scale},
    )
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    replay_scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed(value, scale=replay_scale).sum().backward()
    assert value.grad is not None
    assert replay_scale.grad is not None


@cuda_only
def test_nested_none_outputs_match_eager():
    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value):
            output = self.linear(value)
            return {"main": output, "aux": (None, output.sum())}

    torch.manual_seed(1234)
    module = Module().cuda()
    eager_module = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))

    torch.manual_seed(7)
    graphed_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    eager_input = graphed_input.detach().clone().requires_grad_(True)
    graphed_output = graphed(graphed_input)
    eager_output = eager_module(eager_input)
    assert graphed_output["aux"][0] is None
    assert eager_output["aux"][0] is None
    assert torch.equal(graphed_output["main"], eager_output["main"])
    assert torch.equal(graphed_output["aux"][1], eager_output["aux"][1])

    torch.autograd.backward(
        (graphed_output["main"], graphed_output["aux"][1]),
        (
            torch.ones_like(graphed_output["main"]),
            torch.ones_like(graphed_output["aux"][1]),
        ),
    )
    torch.autograd.backward(
        (eager_output["main"], eager_output["aux"][1]),
        (
            torch.ones_like(eager_output["main"]),
            torch.ones_like(eager_output["aux"][1]),
        ),
    )
    assert torch.equal(graphed_input.grad, eager_input.grad)
    for parameter, eager_parameter in zip(
        module.parameters(), eager_module.parameters()
    ):
        assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_inference_none_outputs_are_preserved():
    class Module(torch.nn.Module):
        def forward(self, value):
            return value.sin(), None

    module = Module().cuda().eval()
    sample = torch.randn(8, device="cuda")
    graphed = make_graphed_callables(module, (sample,))
    value = torch.randn(8, device="cuda")
    output, auxiliary = graphed(value)
    assert auxiliary is None
    assert torch.equal(output, value.sin())


@cuda_only
def test_capture_restores_preexisting_input_and_parameter_grads():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    sample_grad = torch.full_like(sample, 3.0)
    sample.grad = sample_grad
    parameter_grads = []
    for index, parameter in enumerate(module.parameters(), start=1):
        grad = torch.full_like(parameter, float(index))
        parameter.grad = grad
        parameter_grads.append(grad)

    make_graphed_callables(module, (sample,))

    assert sample.grad is sample_grad
    for parameter, original_grad in zip(module.parameters(), parameter_grads):
        assert parameter.grad is original_grad


@cuda_only
@pytest.mark.parametrize("num_warmup_iters", (0, 1))
def test_unused_user_input_still_rejected(num_warmup_iters):
    class Module(torch.nn.Module):
        def forward(self, used, unused):
            return used.square()

    sample_args = (
        torch.randn(4, 16, device="cuda", requires_grad=True),
        torch.randn(4, 16, device="cuda", requires_grad=True),
    )
    with pytest.raises(RuntimeError, match="allow_unused_input=True"):
        make_graphed_callables(
            Module().cuda(), sample_args, num_warmup_iters=num_warmup_iters
        )


@cuda_only
def test_unused_parameter_is_filtered_and_remains_without_grad():
    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)
            self.unused = torch.nn.Parameter(torch.randn(16, device="cuda"))

        def forward(self, value):
            return self.linear(value)

    module = Module().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed(value).sum().backward()
    assert value.grad is not None
    assert module.linear.weight.grad is not None
    assert module.unused.grad is None


@cuda_only
def test_parameter_gradient_set_must_be_stable_across_warmup():
    class Alternating(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.ones(16, device="cuda"))
            self.second = torch.nn.Parameter(torch.ones(16, device="cuda"))
            self.calls = 0

        def forward(self, value):
            parameter = self.first if self.calls % 2 == 0 else self.second
            self.calls += 1
            return value * parameter

    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="receiving gradients changed.*iteration 1"):
        make_graphed_callables(
            Alternating().cuda(),
            (sample,),
            num_warmup_iters=2,
        )


@cuda_only
def test_allow_unused_input_preserves_none_grad_slot():
    def callable_with_unused(used, unused):
        return used.square()

    sample_args = (
        torch.randn(4, 16, device="cuda", requires_grad=True),
        torch.randn(4, 16, device="cuda", requires_grad=True),
    )
    graphed = make_graphed_callables(
        callable_with_unused, sample_args, allow_unused_input=True
    )
    used = torch.randn(4, 16, device="cuda", requires_grad=True)
    unused = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed(used, unused).sum().backward()
    assert used.grad is not None
    assert unused.grad is None


@cuda_only
@pytest.mark.parametrize("use_reentrant", (False, True))
def test_checkpoint_recompute_preserves_explicit_generator_sequence(use_reentrant):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(6789)
    initial_state = generator.get_state().clone()

    def randomized(value):
        random = torch.rand(
            value.shape,
            dtype=value.dtype,
            device=value.device,
            generator=generator,
        )
        return torch.sin(value * random)

    def checkpointed(value):
        return checkpoint(
            randomized,
            value,
            use_reentrant=use_reentrant,
            preserve_rng_state=False,
        )

    sample = torch.ones(8, 8, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        checkpointed,
        (sample,),
        extra_generators=(generator,),
    )
    assert torch.equal(generator.get_state(), initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)

    def eager_randomized(value):
        random = torch.rand(
            value.shape,
            dtype=value.dtype,
            device=value.device,
            generator=eager_generator,
        )
        return torch.sin(value * random)

    graphed_input = torch.ones_like(sample, requires_grad=True)
    eager_input = torch.ones_like(sample, requires_grad=True)
    graphed_output = graphed(graphed_input).clone()
    eager_output = checkpoint(
        eager_randomized,
        eager_input,
        use_reentrant=use_reentrant,
        preserve_rng_state=False,
    )
    graphed_output.sum().backward()
    eager_output.sum().backward()

    assert torch.equal(graphed_output, eager_output)
    assert torch.equal(graphed_input.grad, eager_input.grad)
    assert torch.equal(generator.get_state(), eager_generator.get_state())
