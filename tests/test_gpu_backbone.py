"""C4 GPU-tier test for the release-shaped ordered capture backbone.

The synthetic one-chunk schedule must be behaviorally invisible while forcing
all capture through the TE v2.16 ordered loop: forward layers 0..N-1, then
backward layers N-1..0.
"""

import pytest
import torch

from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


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
    # warmup (callable-outer): f0,b0,f1,b1; capture: f0,f1 then b1,b0
    assert records == [
        ("fwd", 0),
        ("bwd", 0),
        ("fwd", 1),
        ("bwd", 1),
        ("fwd", 0),
        ("fwd", 1),
        ("bwd", 1),
        ("bwd", 0),
    ], records
