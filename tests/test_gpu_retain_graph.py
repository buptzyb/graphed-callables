"""C10 GPU tests for ``retain_graph_in_backward`` (TE #1345)."""

import copy

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@cuda_only
@pytest.mark.parametrize("retain", (False, True))
def test_retain_policy_reaches_capture_backward_only(monkeypatch, retain):
    seen = []
    real_backward = torch.autograd.backward

    def spy(*args, **kwargs):
        seen.append(kwargs.get("retain_graph"))
        return real_backward(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "backward", spy)
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    make_graphed_callables(
        module,
        (sample,),
        num_warmup_iters=2,
        retain_graph_in_backward=retain,
    )
    assert seen == [None, None, retain]


class _SaveCaptureOutput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)
        self.saved_output = None

    def forward(self, value):
        output = torch.nn.functional.gelu(self.linear(value))
        self.saved_output = output
        return output


@cuda_only
def test_retain_true_preserves_capture_time_autograd_graph():
    retained = _SaveCaptureOutput().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    make_graphed_callables(
        retained,
        (sample,),
        retain_graph_in_backward=True,
    )
    retained_grads = torch.autograd.grad(
        retained.saved_output.sum(), tuple(retained.parameters())
    )
    assert all(gradient is not None for gradient in retained_grads)

    released = _SaveCaptureOutput().cuda()
    released_sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    make_graphed_callables(released, (released_sample,))
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(
            released.saved_output.sum(), tuple(released.parameters())
        )


@cuda_only
def test_retain_graph_numerics_and_gradients_are_unchanged():
    torch.manual_seed(1234)
    retained_module = torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.GELU()
    ).cuda()
    default_module = copy.deepcopy(retained_module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    retained = make_graphed_callables(
        retained_module,
        (sample.detach().clone().requires_grad_(True),),
        retain_graph_in_backward=True,
    )
    default = make_graphed_callables(
        default_module,
        (sample.detach().clone().requires_grad_(True),),
    )

    torch.manual_seed(7)
    retained_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    default_input = retained_input.detach().clone().requires_grad_(True)
    retained_output = retained(retained_input)
    default_output = default(default_input)
    retained_output.backward(torch.ones_like(retained_output))
    default_output.backward(torch.ones_like(default_output))

    assert torch.equal(retained_output, default_output)
    assert torch.equal(retained_input.grad, default_input.grad)
    for retained_parameter, default_parameter in zip(
        retained_module.parameters(), default_module.parameters()
    ):
        assert torch.equal(retained_parameter.grad, default_parameter.grad)


@cuda_only
def test_retain_graph_does_not_enable_higher_order_replay_gradients():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module,
        (sample,),
        retain_graph_in_backward=True,
    )
    replay_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    first_gradient = torch.autograd.grad(
        graphed(replay_input).sum(), replay_input, create_graph=True
    )[0]
    assert not first_gradient.requires_grad
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(first_gradient.sum(), replay_input)
