"""C13 GPU tests for TE PR #2937 parameter-gradient lifetime."""

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDER_2X2 = [1, 2, 1, 2, -2, -1, -2, -1]


def _graphed_linear(**kwargs):
    torch.manual_seed(1234)
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,), **kwargs)
    return graphed, module


def _one_step(graphed, module, grad_value):
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value)
    output.backward(torch.full_like(output, grad_value))
    grads = [parameter.grad for parameter in module.parameters()]
    for parameter in module.parameters():
        parameter.grad = None
    return value.grad, grads


@cuda_only
def test_param_grads_survive_next_replay():
    graphed, module = _graphed_linear()
    torch.manual_seed(7)
    _, first = _one_step(graphed, module, 0.5)
    snapshots = [grad.clone() for grad in first]
    _, second = _one_step(graphed, module, 2.0)
    for held, snapshot in zip(first, snapshots):
        assert torch.equal(held, snapshot)
    for first_grad, second_grad in zip(first, second):
        assert first_grad.data_ptr() != second_grad.data_ptr()


@cuda_only
def test_public_opt_out_exposes_static_buffers():
    graphed, module = _graphed_linear(clone_param_grads_on_return=False)
    torch.manual_seed(7)
    _, first = _one_step(graphed, module, 0.5)
    snapshots = [grad.clone() for grad in first]
    _, second = _one_step(graphed, module, 2.0)
    for first_grad, second_grad in zip(first, second):
        assert first_grad.data_ptr() == second_grad.data_ptr()
    assert any(not torch.equal(held, snapshot) for held, snapshot in zip(first, snapshots))


@cuda_only
def test_input_grads_are_not_cloned_by_parameter_policy():
    graphed, module = _graphed_linear()
    torch.manual_seed(7)
    first_input_grad, _ = _one_step(graphed, module, 0.5)
    second_input_grad, _ = _one_step(graphed, module, 2.0)
    assert first_input_grad.data_ptr() == second_input_grad.data_ptr()


@cuda_only
def test_skip_backward_post_hook_opts_one_parameter_out():
    torch.manual_seed(1234)
    module = torch.nn.Linear(16, 16).cuda()
    module.weight.skip_backward_post_hook = True
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    torch.manual_seed(7)

    _, first = _one_step(graphed, module, 0.5)
    _, second = _one_step(graphed, module, 2.0)
    assert first[0].data_ptr() == second[0].data_ptr()
    assert first[1].data_ptr() != second[1].data_ptr()


@cuda_only
def test_param_grads_survive_later_ordered_replays():
    torch.manual_seed(1234)
    modules = (
        torch.nn.Linear(16, 16).cuda(),
        torch.nn.Linear(16, 16).cuda(),
    )
    sample_args = tuple((torch.randn(4, 16, device="cuda", requires_grad=True),) for _ in range(4))
    graphed = make_graphed_callables(
        modules,
        sample_args,
        _order=ORDER_2X2,
    )

    def step(grad_value):
        first_hidden = graphed[0](torch.randn(4, 16, device="cuda", requires_grad=True))
        first_output = graphed[2](first_hidden)
        second_hidden = graphed[1](torch.randn(4, 16, device="cuda", requires_grad=True))
        second_output = graphed[3](second_hidden)
        first_output.backward(torch.full_like(first_output, grad_value))
        second_output.backward(torch.full_like(second_output, grad_value))
        gradients = [parameter.grad for module in modules for parameter in module.parameters()]
        for module in modules:
            for parameter in module.parameters():
                parameter.grad = None
        return gradients

    first_gradients = step(0.5)
    snapshots = [gradient.clone() for gradient in first_gradients]
    step(2.0)
    for gradient, snapshot in zip(first_gradients, snapshots):
        assert torch.equal(gradient, snapshot)
