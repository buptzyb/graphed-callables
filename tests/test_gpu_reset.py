"""C14 GPU tests for per-invocation graph reset (TE #2367)."""

import copy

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
def test_ordered_wrapper_reset_is_per_invocation_and_recapturable():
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
    )
    assert module.forward.__func__ is original_forward

    first_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    second_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    first_output = graphed[0](first_value)
    first_output.sum().backward()
    graphed[0].reset()
    graphed[0].reset()

    # Reset is bound to one capture slot; the other invocation remains valid.
    second_output = graphed[1](second_value)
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
    )
    recaptured_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    assert torch.equal(recaptured[0](recaptured_value), module(recaptured_value))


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
