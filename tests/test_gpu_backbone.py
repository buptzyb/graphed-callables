"""C4-C5 GPU-tier tests for ordered capture and mode boundaries.

C4 forces the synthetic one-chunk schedule through the TE v2.16 ordered loop.
C5 covers zero warmup and the training/inference capture boundary.
"""

import copy

import pytest
import torch

from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _mlp():
    return torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16)
    ).cuda()


@cuda_only
def test_zero_warmup_iters_parity():
    """Zero warmup works after the caller performs lazy initialization."""
    torch.manual_seed(1234)
    m_ours = _mlp()
    m_native = copy.deepcopy(m_ours)
    x = torch.randn(4, 16, device="cuda", requires_grad=True)

    # Warm up on a side stream so AccumulateGrad nodes are compatible with the
    # subsequent capture-time backward.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for module in (m_ours, m_native):
            y = module(x.detach().clone().requires_grad_(True))
            y.backward(torch.ones_like(y))
            for parameter in module.parameters():
                parameter.grad = None
    torch.cuda.synchronize()

    g_ours = make_graphed_callables(
        m_ours, (x.detach().clone().requires_grad_(True),), num_warmup_iters=0
    )
    g_native = torch.cuda.make_graphed_callables(
        m_native, (x.detach().clone().requires_grad_(True),), num_warmup_iters=0
    )
    torch.manual_seed(7)
    native_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    ours_input = native_input.detach().clone().requires_grad_(True)
    ours_output, native_output = g_ours(ours_input), g_native(native_input)
    ours_output.backward(torch.ones_like(ours_output))
    native_output.backward(torch.ones_like(native_output))
    assert torch.equal(ours_output, native_output)
    assert torch.equal(ours_input.grad, native_input.grad)
    for ours_parameter, native_parameter in zip(
        m_ours.parameters(), m_native.parameters()
    ):
        assert torch.equal(ours_parameter.grad, native_parameter.grad)


@cuda_only
def test_capture_order_fwd_then_reverse_bwd():
    """The canonical schedule must capture fwd 1..N then bwd N..1."""
    records = []

    class Marker(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, tag):
            ctx.tag = tag
            records.append(("fwd", tag))
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            records.append(("bwd", ctx.tag))
            return g, None

    class M(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)
            self.tag = tag

        def forward(self, x):
            return Marker.apply(self.lin(x), self.tag)

    ms = (M(0).cuda(), M(1).cuda())
    args = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),) for _ in range(2)
    )
    make_graphed_callables(ms, args, num_warmup_iters=1)
    # TE PR #2831 makes warmup follow the same complete schedule as capture.
    assert records == [
        ("fwd", 0),
        ("fwd", 1),
        ("bwd", 1),
        ("bwd", 0),
        ("fwd", 0),
        ("fwd", 1),
        ("bwd", 1),
        ("bwd", 0),
    ], records


@cuda_only
def test_inference_mode_forward_only_graphing():
    """All-eval callables capture forward-only and replay like eager."""
    torch.manual_seed(1234)
    module = torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.Dropout(p=0.5)
    ).cuda().eval()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(module, (sample,))
    torch.manual_seed(7)
    replay_input = torch.randn(4, 16, device="cuda")
    with torch.no_grad():
        output = graphed(replay_input)
        reference_output = reference(replay_input)
    assert torch.equal(output, reference_output)


@cuda_only
def test_inference_mode_skips_backward_capture():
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
            return Marker.apply(self.linear(value))

    module = Module().cuda().eval()
    sample = torch.randn(4, 16, device="cuda")
    make_graphed_callables(module, (sample,), num_warmup_iters=1)
    assert records == ["forward", "forward"]


@cuda_only
def test_inference_mode_backward_raises_clearly():
    module = _mlp().eval()
    sample = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(module, (sample,))
    output = graphed(torch.randn(4, 16, device="cuda"))
    with pytest.raises(RuntimeError, match="inference mode"):
        output.sum().backward()


@cuda_only
def test_inference_mode_module_falls_back_after_train():
    """Changing state after graphing restores the original eager forward."""
    module = _mlp().eval()
    sample = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(module, (sample,))
    module.train()
    replay_input = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(replay_input)
    output.sum().backward()
    assert replay_input.grad is not None
