"""C5 GPU tests for the canonical ordered warmup and capture backbone."""

import weakref

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@cuda_only
def test_each_warmup_iteration_and_capture_follow_complete_schedule():
    records = []

    class Marker(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, tag):
            ctx.tag = tag
            records.append(("fwd", tag))
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            records.append(("bwd", ctx.tag))
            return grad, None

    class Module(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)
            self.tag = tag

        def forward(self, x):
            return Marker.apply(self.linear(x), self.tag)

    modules = (Module(0).cuda(), Module(1).cuda())
    sample_args = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in modules
    )

    make_graphed_callables(modules, sample_args, num_warmup_iters=2)

    one_schedule = [
        ("fwd", 0),
        ("fwd", 1),
        ("bwd", 1),
        ("bwd", 0),
    ]
    assert records == one_schedule * 3


@cuda_only
def test_ordered_backbone_preserves_tuple_replay_contract():
    modules = (
        torch.nn.Linear(8, 8).cuda(),
        torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()).cuda(),
    )
    sample_args = tuple(
        (torch.randn(2, 8, device="cuda", requires_grad=True),)
        for _ in modules
    )
    graphed = make_graphed_callables(modules, sample_args, num_warmup_iters=1)

    inputs = [
        torch.randn(2, 8, device="cuda", requires_grad=True) for _ in modules
    ]
    outputs = [func(value) for func, value in zip(graphed, inputs)]
    for output in reversed(outputs):
        output.sum().backward()
    assert all(value.grad is not None for value in inputs)


@cuda_only
def test_synthetic_warmup_releases_outputs_after_matching_backward():
    """A consumed output is gone before the schedule reaches the next backward."""
    output_refs = [None, None]

    class Marker(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, module_idx):
            ctx.module_idx = module_idx
            ctx.is_capture = torch.cuda.is_current_stream_capturing()
            return value * 2

        @staticmethod
        def backward(ctx, grad):
            if not ctx.is_capture and ctx.module_idx == 0:
                assert output_refs[1] is not None
                assert output_refs[1]() is None
            return grad * 2, None

    class Module(torch.nn.Module):
        def __init__(self, module_idx):
            super().__init__()
            self.module_idx = module_idx

        def forward(self, value):
            output = Marker.apply(value, self.module_idx)
            if not torch.cuda.is_current_stream_capturing():
                output_refs[self.module_idx] = weakref.ref(output)
            return output

    modules = tuple(Module(index).cuda() for index in range(2))
    make_graphed_callables(
        modules,
        tuple(
            (torch.ones(4, 8, device="cuda", requires_grad=True),)
            for _ in modules
        ),
        num_warmup_iters=2,
    )

    assert all(output_ref is not None and output_ref() is None for output_ref in output_refs)
