"""C8 GPU tests for inference capture and zero-warmup boundaries."""

import copy
import weakref

import pytest
import torch

from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _mlp():
    return torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 16),
    ).cuda()


@cuda_only
def test_zero_warmup_matches_native_after_caller_lazy_initialization():
    torch.manual_seed(1234)
    ours_module = _mlp()
    native_module = copy.deepcopy(ours_module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for module in (ours_module, native_module):
            value = sample.detach().clone().requires_grad_(True)
            output = module(value)
            output.backward(torch.ones_like(output))
            for parameter in module.parameters():
                parameter.grad = None
    torch.cuda.synchronize()

    ours = make_graphed_callables(
        ours_module,
        (sample.detach().clone().requires_grad_(True),),
        num_warmup_iters=0,
    )
    native = torch.cuda.make_graphed_callables(
        native_module,
        (sample.detach().clone().requires_grad_(True),),
        num_warmup_iters=0,
    )

    torch.manual_seed(7)
    native_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    ours_input = native_input.detach().clone().requires_grad_(True)
    ours_output = ours(ours_input)
    native_output = native(native_input)
    ours_output.backward(torch.ones_like(ours_output))
    native_output.backward(torch.ones_like(native_output))

    assert torch.equal(ours_output, native_output)
    assert torch.equal(ours_input.grad, native_input.grad)
    for ours_parameter, native_parameter in zip(
        ours_module.parameters(), native_module.parameters()
    ):
        assert torch.equal(ours_parameter.grad, native_parameter.grad)


@cuda_only
def test_inference_capture_is_forward_only_and_matches_eager():
    records = []

    class Marker(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            records.append("forward")
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            records.append("backward")
            return grad

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value):
            return Marker.apply(self.linear(value)).relu()

    torch.manual_seed(1234)
    module = Module().cuda().eval()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(module, (sample,), num_warmup_iters=1)
    assert records == ["forward", "forward"]

    replay_input = torch.randn(4, 16, device="cuda")
    with torch.no_grad():
        output = graphed(replay_input)
        reference_output = reference(replay_input)
    assert torch.equal(output, reference_output)
    assert records == ["forward", "forward", "forward"]


@cuda_only
def test_inference_warmup_releases_each_forward_output_immediately():
    """Inference warmup never retains outputs for nonexistent backward steps."""
    previous_output = [None]

    class Module(torch.nn.Module):
        def forward(self, value):
            is_warmup = not torch.cuda.is_current_stream_capturing()
            if is_warmup and previous_output[0] is not None:
                assert previous_output[0]() is None
            output = value * 2
            if is_warmup:
                previous_output[0] = weakref.ref(output)
            return output

    modules = tuple(Module().cuda().eval() for _ in range(2))
    make_graphed_callables(
        modules,
        tuple((torch.ones(4, 8, device="cuda"),) for _ in modules),
        num_warmup_iters=2,
    )
    assert previous_output[0] is not None
    assert previous_output[0]() is None


@cuda_only
def test_inference_graphed_backward_raises_clear_error():
    module = _mlp().eval()
    sample = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(module, (sample,))
    output = graphed(torch.randn(4, 16, device="cuda"))
    with pytest.raises(RuntimeError, match="graphed in inference mode"):
        output.sum().backward()


@cuda_only
def test_inference_module_falls_back_to_eager_after_train_transition():
    module = _mlp().eval()
    sample = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(module, (sample,))
    module.train()

    replay_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(replay_input)
    output.sum().backward()
    assert replay_input.grad is not None


@cuda_only
def test_inference_hooks_run_only_for_forward_schedule_steps():
    events = []

    class Module(torch.nn.Module):
        def forward(self, value):
            events.append(("body", torch.cuda.is_current_stream_capturing()))
            return value.sin()

    module = Module().cuda().eval()
    sample = torch.randn(8, device="cuda")

    def hook(kind):
        def callback(original_callable):
            assert original_callable is module
            events.append((kind, torch.cuda.is_current_stream_capturing()))

        return callback

    hooks = {
        kind: {"marker": hook(kind)}
        for kind in (
            "forward_pre_hooks",
            "forward_hooks",
            "backward_pre_hooks",
            "backward_hooks",
        )
    }
    make_graphed_callables(
        module,
        (sample,),
        num_warmup_iters=1,
        pre_warmup_hook=lambda: events.append(("pre_warmup", False)),
        post_warmup_hook=lambda: events.append(("post_warmup", False)),
        capture_time_hooks=[hooks],
    )
    assert events == [
        ("pre_warmup", False),
        ("forward_pre_hooks", False),
        ("body", False),
        ("forward_hooks", False),
        ("post_warmup", False),
        ("forward_pre_hooks", False),
        ("body", True),
        ("forward_hooks", False),
    ]


@cuda_only
def test_zero_warmup_still_calls_global_boundary_hooks_once():
    events = []
    module = torch.nn.Linear(4, 4).cuda()
    sample = torch.randn(2, 4, device="cuda", requires_grad=True)

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        module(sample).sum().backward()
        sample.grad = None
        for parameter in module.parameters():
            parameter.grad = None
    torch.cuda.synchronize()

    def capture_hook(kind):
        def callback(original_callable):
            assert original_callable is module
            events.append((kind, torch.cuda.is_current_stream_capturing()))

        return callback

    hook_kinds = ("forward_pre_hooks", "forward_hooks", "backward_pre_hooks", "backward_hooks")
    make_graphed_callables(
        module,
        (sample,),
        num_warmup_iters=0,
        pre_warmup_hook=lambda: events.append("pre"),
        post_warmup_hook=lambda: events.append("post"),
        capture_time_hooks=[{kind: {"marker": capture_hook(kind)} for kind in hook_kinds}],
    )
    assert events == [
        "pre",
        "post",
        ("forward_pre_hooks", False),
        ("forward_hooks", False),
        ("backward_pre_hooks", False),
        ("backward_hooks", False),
    ]


@cuda_only
def test_zero_warmup_preserves_explicit_generator_replay_contract():
    generator = torch.Generator(device="cuda")

    def randomized(value):
        return value * torch.rand(
            value.shape,
            dtype=value.dtype,
            device=value.device,
            generator=generator,
        )

    sample = torch.ones(8, 8, device="cuda", requires_grad=True)
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        initialized = randomized(sample)
        initialized.sum().backward()
        sample.grad = None
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    generator.manual_seed(9876)
    initial_state = generator.get_state().clone()
    graphed = make_graphed_callables(
        randomized,
        (sample,),
        num_warmup_iters=0,
        extra_generators=(generator,),
    )
    assert torch.equal(generator.get_state(), initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    expected_input = torch.ones_like(sample)
    expected = expected_input * torch.rand(
        expected_input.shape,
        dtype=expected_input.dtype,
        device=expected_input.device,
        generator=eager_generator,
    )
    actual = graphed(torch.ones_like(sample)).clone()
    assert torch.equal(actual, expected)
    assert torch.equal(generator.get_state(), eager_generator.get_state())
