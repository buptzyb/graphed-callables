"""C16 GPU tests for per-invocation graph reset (TE #2367)."""

import copy
import gc
import weakref

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@cuda_only
def test_plain_callable_reset_releases_both_graphs_and_allows_recapture():
    def callable_to_graph(value, weight):
        return torch.relu(value @ weight)

    torch.manual_seed(1234)
    weight = torch.randn(16, 16, device="cuda", requires_grad=True)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(callable_to_graph, (sample, weight))

    torch.manual_seed(7)
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output_before_reset = graphed(value, weight)
    output_snapshot = output_before_reset.detach().clone()
    graphed.reset()

    with pytest.raises(RuntimeError):
        graphed(torch.randn_like(value, requires_grad=True), weight)
    with pytest.raises(RuntimeError):
        output_before_reset.sum().backward()

    recapture_sample = sample.detach().clone().requires_grad_(True)
    recaptured = make_graphed_callables(
        callable_to_graph,
        (recapture_sample, weight),
    )
    recapture_value = value.detach().clone().requires_grad_(True)
    recaptured_output = recaptured(recapture_value, weight)
    recaptured_output.sum().backward()
    assert torch.equal(recaptured_output, output_snapshot)
    assert recapture_value.grad is not None
    assert weight.grad is not None


@cuda_only
def test_reset_allows_recapture_with_a_different_generator_set():
    first_generator = torch.Generator(device="cuda").manual_seed(111)
    second_generator = torch.Generator(device="cuda").manual_seed(222)
    first_initial_state = first_generator.get_state().clone()
    second_initial_state = second_generator.get_state().clone()
    active_generator = [first_generator]

    def random_callable(value):
        noise = torch.rand(
            value.shape,
            dtype=value.dtype,
            device=value.device,
            generator=active_generator[0],
        )
        return value * noise

    sample = torch.ones(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        random_callable,
        (sample,),
        extra_generators=(first_generator,),
    )
    assert torch.equal(first_generator.get_state(), first_initial_state)
    assert torch.equal(second_generator.get_state(), second_initial_state)

    old_value = torch.ones(4, 16, device="cuda", requires_grad=True)
    graphed(old_value).sum().backward()
    first_state_after_replay = first_generator.get_state().clone()
    assert not torch.equal(first_state_after_replay, first_initial_state)
    graphed.reset()

    active_generator[0] = second_generator
    recaptured = make_graphed_callables(
        random_callable,
        (sample.detach().clone().requires_grad_(True),),
        extra_generators=(second_generator,),
    )
    assert torch.equal(first_generator.get_state(), first_state_after_replay)
    assert torch.equal(second_generator.get_state(), second_initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(second_initial_state)
    value = torch.full((4, 16), 2.0, device="cuda", requires_grad=True)
    eager_value = value.detach().clone().requires_grad_(True)
    output = recaptured(value)
    eager_output = eager_value * torch.rand(
        eager_value.shape,
        dtype=eager_value.dtype,
        device=eager_value.device,
        generator=eager_generator,
    )
    output.sum().backward()
    eager_output.sum().backward()
    assert torch.equal(output, eager_output)
    assert torch.equal(value.grad, eager_value.grad)
    assert torch.equal(second_generator.get_state(), eager_generator.get_state())


@cuda_only
def test_ordered_reset_is_per_invocation_and_composes_with_reuse_and_streams():
    torch.manual_seed(1234)
    module = torch.nn.Linear(16, 16).cuda()
    eager_module = copy.deepcopy(module)
    original_forward = module.forward.__func__
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in range(2)
    )
    graphed = make_graphed_callables(
        (module,),
        samples,
        _order=[1, -1, 1, -1],
        _reuse_graph_input_output_buffers=True,
    )
    assert module.forward.__func__ is original_forward

    first_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    first_output = graphed[0](
        first_value,
        cuda_graph_stream=torch.cuda.Stream(),
    )
    first_output.sum().backward()
    graphed[0].reset()
    graphed[0].reset()

    # Reset is bound to one capture slot; the other invocation remains valid.
    second_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    second_output = graphed[1](
        second_value,
        cuda_graph_stream=torch.cuda.Stream(),
    )
    eager_second_value = second_value.detach().clone().requires_grad_(True)
    eager_second_output = eager_module(eager_second_value)
    second_output.sum().backward()
    eager_second_output.sum().backward()
    assert torch.equal(second_output, eager_second_output)
    assert torch.equal(second_value.grad, eager_second_value.grad)
    with pytest.raises(RuntimeError):
        graphed[0](torch.randn_like(first_value, requires_grad=True))

    # Explicit order never replaced module.forward, so the same original
    # module can be captured again after all old invocation graphs are reset.
    graphed[1].reset()
    for parameter in module.parameters():
        parameter.grad = None
    recaptured = make_graphed_callables(
        (module,),
        tuple(
            (sample[0].detach().clone().requires_grad_(True),)
            for sample in samples
        ),
        _order=[1, -1, 1, -1],
        _reuse_graph_input_output_buffers=True,
    )
    recaptured_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    assert torch.equal(recaptured[0](recaptured_value), module(recaptured_value))


@cuda_only
def test_synthetic_module_cannot_be_recaptured_in_place_after_reset():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    graphed.reset()
    with pytest.raises(RuntimeError):
        make_graphed_callables(
            module,
            (sample.detach().clone().requires_grad_(True),),
        )


@cuda_only
def test_attached_reset_shadows_existing_module_method():
    class ModuleWithReset(torch.nn.Linear):
        def __init__(self):
            super().__init__(16, 16)
            self.original_reset_calls = 0

        def reset(self):
            self.original_reset_calls += 1

    module = ModuleWithReset().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    assert graphed is module
    graphed.reset()
    assert module.original_reset_calls == 0


@cuda_only
def test_reset_releases_only_selected_callable_static_state():
    """Reset drops one invocation's captured output without retaining peers."""

    class CaptureOutputModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.capture_output = None

        def forward(self, value):
            output = value * 2
            if torch.cuda.is_current_stream_capturing():
                self.capture_output = weakref.ref(output)
            return output

    modules = tuple(CaptureOutputModule().cuda() for _ in range(2))
    graphed = make_graphed_callables(
        modules,
        tuple(
            (torch.ones(4, device="cuda", requires_grad=True),)
            for _ in modules
        ),
    )
    capture_outputs = tuple(module.capture_output for module in modules)
    assert all(output is not None and output() is not None for output in capture_outputs)

    graphed[0].reset()
    graphed[0].reset()
    gc.collect()
    assert capture_outputs[0]() is None
    assert capture_outputs[1]() is not None

    output = graphed[1](torch.randn(4, device="cuda", requires_grad=True))
    output.sum().backward()
    del output
    graphed[1].reset()
    gc.collect()
    assert capture_outputs[1]() is None


@cuda_only
@pytest.mark.parametrize("with_order", (False, True))
def test_reset_rejects_forward_backward_and_eager_fallback(with_order):
    """Reset is idempotent and terminal for every core replay entry point."""

    class Module(torch.nn.Module):
        def forward(self, value):
            return value * 2

    module = Module().cuda()
    sample = torch.ones(4, device="cuda", requires_grad=True)
    options = {}
    callables = module
    sample_args = (sample,)
    if with_order:
        options = {"_order": [1, -1], "_num_layers_per_chunk": [1]}
        callables = (module,)
        sample_args = ((sample,),)

    graphed = make_graphed_callables(callables, sample_args, **options)
    invocation = graphed[0] if with_order else graphed
    output = invocation(torch.randn_like(sample, requires_grad=True))
    torch.cuda.synchronize()

    invocation.reset()
    invocation.reset()
    if not with_order:
        module.eval()

    error = "has been reset and can no longer be used"
    with pytest.raises(RuntimeError, match=error):
        invocation(torch.randn_like(sample, requires_grad=True))
    with pytest.raises(RuntimeError, match=error):
        output.sum().backward()
