"""C2 GPU-tier differential parity matrix vs torch.cuda.make_graphed_callables.

The identity anchor: outside explicitly documented extensions such as C12's
unused-module-parameter filtering, graphed_callables must behave identically
to the native implementation. Every case builds two weight-identical replicas,
graphs one with each implementation, drives both with identical inputs, and
compares outputs and all gradients bitwise.
"""

import copy

import pytest
import torch

from graphed_callables import is_graph_capturing, make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

IMPLS = {
    "ours": make_graphed_callables,
    "native": torch.cuda.make_graphed_callables,
}


def _mlp():
    return torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16)
    ).cuda()


def _pair(module_factory):
    torch.manual_seed(1234)
    m = module_factory()
    return m, copy.deepcopy(m)


def _drive(graphed, module, n_iters=3, in_dim=16):
    """Run fwd+bwd n_iters times; return outputs and grads."""
    outs, input_grads, param_grads = [], [], []
    for i in range(n_iters):
        torch.manual_seed(1000 + i)
        x = torch.randn(4, in_dim, device="cuda", requires_grad=True)
        y = graphed(x)
        y.backward(torch.full_like(y, 0.5))
        outs.append(y.detach().clone())
        input_grads.append(x.grad.detach().clone())
        param_grads.append([p.grad.detach().clone() for p in module.parameters()])
        for p in module.parameters():
            p.grad = None
    return outs, input_grads, param_grads


def _assert_equal_runs(runs_a, runs_b):
    outs_a, ig_a, pg_a = runs_a
    outs_b, ig_b, pg_b = runs_b
    for a, b in zip(outs_a, outs_b):
        assert torch.equal(a, b), "outputs differ"
    for a, b in zip(ig_a, ig_b):
        assert torch.equal(a, b), "input grads differ"
    for ps_a, ps_b in zip(pg_a, pg_b):
        for a, b in zip(ps_a, ps_b):
            assert torch.equal(a, b), "param grads differ"


@cuda_only
def test_single_module_parity():
    m_ours, m_native = _pair(_mlp)
    x = torch.randn(4, 16, device="cuda", requires_grad=True)
    g_ours = make_graphed_callables(m_ours, (x.detach().clone().requires_grad_(True),))
    g_native = torch.cuda.make_graphed_callables(m_native, (x.detach().clone().requires_grad_(True),))
    _assert_equal_runs(_drive(g_ours, m_ours), _drive(g_native, m_native))


@cuda_only
def test_module_tuple_parity():
    """Tuple callables, driven in-contract: fwd1, fwd2 ... then bwd2, bwd1."""

    def factory():
        return (
            torch.nn.Linear(16, 16).cuda(),
            torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU()).cuda(),
        )

    def drive_pair(gs, ms):
        records = []
        for i in range(3):
            torch.manual_seed(1000 + i)
            xs = [
                torch.randn(4, 16, device="cuda", requires_grad=True)
                for _ in range(2)
            ]
            ys = [g(x) for g, x in zip(gs, xs)]  # fwd order
            for y in reversed(ys):  # bwd in reverse order
                y.backward(torch.full_like(y, 0.5))
            records.append(
                (
                    [y.detach().clone() for y in ys],
                    [x.grad.detach().clone() for x in xs],
                    [
                        [p.grad.detach().clone() for p in m.parameters()]
                        for m in ms
                    ],
                )
            )
            for m in ms:
                for p in m.parameters():
                    p.grad = None
        return records

    torch.manual_seed(1234)
    ms_ours = factory()
    ms_native = tuple(copy.deepcopy(m) for m in ms_ours)

    args = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),) for _ in range(2)
    )
    gs_ours = make_graphed_callables(ms_ours, args)
    gs_native = torch.cuda.make_graphed_callables(
        ms_native, tuple((a[0].detach().clone().requires_grad_(True),) for a in args)
    )
    rec_ours = drive_pair(gs_ours, ms_ours)
    rec_native = drive_pair(gs_native, ms_native)
    for (yo, xo, po), (yn, xn, pn) in zip(rec_ours, rec_native):
        for a, b in zip(yo, yn):
            assert torch.equal(a, b)
        for a, b in zip(xo, xn):
            assert torch.equal(a, b)
        for la, lb in zip(po, pn):
            for a, b in zip(la, lb):
                assert torch.equal(a, b)


@cuda_only
def test_plain_callable_parity():
    """Plain function; weight passed through sample_args so it joins the input surface."""

    def f(x, w):
        return torch.relu(x @ w)

    results = {}
    for name, impl in IMPLS.items():
        torch.manual_seed(1234)
        w = torch.randn(16, 16, device="cuda", requires_grad=True)
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        g = impl(f, (x, w))
        torch.manual_seed(7)
        xi = torch.randn(4, 16, device="cuda", requires_grad=True)
        y = g(xi, w)
        y.backward(torch.ones_like(y))
        results[name] = (y.detach().clone(), xi.grad.clone(), w.grad.clone())
    for a, b in zip(results["ours"], results["native"]):
        assert torch.equal(a, b)


@cuda_only
def test_unused_input_parity():
    """allow_unused_input=True: unused input keeps None grad; used-path grads match."""

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x, unused):
            return self.lin(x)

    results = {}
    for name, impl in IMPLS.items():
        torch.manual_seed(1234)
        m = M().cuda()
        args = (
            torch.randn(4, 16, device="cuda", requires_grad=True),
            torch.randn(4, 16, device="cuda", requires_grad=True),
        )
        g = impl(m, args, allow_unused_input=True)
        torch.manual_seed(7)
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        u = torch.randn(4, 16, device="cuda", requires_grad=True)
        y = g(x, u)
        y.backward(torch.ones_like(y))
        assert u.grad is None, "unused input must keep None grad"
        results[name] = (y.detach().clone(), x.grad.detach().clone())
    for a, b in zip(results["ours"], results["native"]):
        assert torch.equal(a, b)


@cuda_only
def test_explicit_pool_parity():
    """Both impls given the same user pool; numerics must match the default-pool path."""
    pool = torch.cuda.graph_pool_handle()
    m_ours, m_native = _pair(_mlp)
    x = torch.randn(4, 16, device="cuda", requires_grad=True)
    g_ours = make_graphed_callables(m_ours, (x.detach().clone().requires_grad_(True),), pool=pool)
    g_native = torch.cuda.make_graphed_callables(m_native, (x.detach().clone().requires_grad_(True),), pool=pool)
    _assert_equal_runs(_drive(g_ours, m_ours), _drive(g_native, m_native))


@cuda_only
def test_dropout_rng_parity():
    def factory():
        torch.manual_seed(1234)
        return torch.nn.Sequential(
            torch.nn.Linear(16, 16), torch.nn.Dropout(p=0.5)
        ).cuda()

    results = {}
    for name, impl in IMPLS.items():
        m = factory()
        torch.cuda.manual_seed(4321)
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        g = impl(m, (x,))
        torch.cuda.manual_seed(777)
        torch.manual_seed(777)
        xi = torch.randn(4, 16, device="cuda", requires_grad=True)
        y = g(xi)
        results[name] = y.detach().clone()
    assert torch.equal(results["ours"], results["native"])


@cuda_only
def test_capture_flags_wired():
    """The graphed callable must observe is_graph_capturing()==True during
    warmup/capture, False after; replay skips the python body entirely."""
    seen = []

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x):
            seen.append(is_graph_capturing())
            return self.lin(x)

    m = M().cuda()
    x = torch.randn(4, 16, device="cuda", requires_grad=True)
    g = make_graphed_callables(m, (x,))
    assert seen and all(seen), f"flag not observed during warmup/capture: {seen}"
    assert is_graph_capturing() is False
    seen.clear()
    _ = g(torch.randn(4, 16, device="cuda", requires_grad=True))
    assert seen == [], "replay must not run the python body"


@cuda_only
def test_posthoc_module_hooks_fire():
    """Native contract: hooks registered AFTER graphing fire around replay."""
    m_ours, _ = _pair(_mlp)
    x = torch.randn(4, 16, device="cuda", requires_grad=True)
    g = make_graphed_callables(m_ours, (x,))
    fired = []
    m_ours.register_forward_hook(lambda mod, i, o: fired.append(1))
    _ = g(torch.randn(4, 16, device="cuda", requires_grad=True))
    assert fired == [1]


@cuda_only
def test_autocast_cache_rejected():
    """CPU-only torch silently disables CUDA autocast, so this check is GPU-tier."""
    lin = torch.nn.Linear(4, 4).cuda()
    x = torch.randn(2, 4, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16, cache_enabled=True):
        with pytest.raises(RuntimeError, match="autocast caching"):
            make_graphed_callables(lin, (x,))


class _Holder:
    pass


def _plant_garbage_graph():
    """Create a dead reference cycle holding a captured CUDA graph."""
    g1 = torch.cuda.CUDAGraph()
    x = torch.zeros(64, device="cuda")
    with torch.cuda.graph(g1):
        x += 1
    a, b = _Holder(), _Holder()
    a.other, b.other = b, a
    a.graph = g1  # dead cycle -> reclaimable only by the cycle collector


@cuda_only
@pytest.mark.xfail(
    reason="Baseline-torch hazard (TE #2092 scenario): destroying a garbage "
    "graph while another capture is active invalidates the capture. "
    "Reproduces on torch 2.11.0a0+a6c236b9fd1 (NGC 26.03). If this ever "
    "XPASSes, upstream fixed it and _graph_context_wrapper can be dropped.",
    strict=False,
)
def test_gc_hazard_exists_in_baseline_torch():
    import gc

    gc.disable()  # keep the cycle alive until we collect mid-capture
    try:
        _plant_garbage_graph()
        g2 = torch.cuda.CUDAGraph()
        buf = torch.zeros(64, device="cuda")
        with torch.cuda.graph(g2):
            buf += 1
            gc.collect()  # destroys g1's cycle while g2's capture is active
        g2.replay()
        torch.cuda.synchronize()
    finally:
        gc.enable()


@cuda_only
def test_capture_disables_automatic_gc():
    """TE #2092 revived: _graph_context_wrapper must disable the automatic
    cycle collector exactly during capture (warmup untouched), so a pending
    graph-holding cycle can never be reclaimed while a capture is active.
    Note gc.disable() only stops *automatic* collection — which is precisely
    the hazard: allocation-triggered collection firing mid-capture."""
    import gc

    observed = []

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x):
            observed.append(gc.isenabled())
            # allocation pressure that would provoke automatic collection
            for _ in range(500):
                a = []
                a.append(a)
            return self.lin(x)

    assert gc.isenabled(), "test requires automatic gc on entry"
    _plant_garbage_graph()
    m = M().cuda()
    x = torch.randn(4, 16, device="cuda", requires_grad=True)
    g = make_graphed_callables(m, (x,))
    # 3 warmup invocations (gc untouched) + 1 capture invocation (gc disabled)
    assert observed[:-1] == [True] * (len(observed) - 1), observed
    assert observed[-1] is False, "gc must be disabled during capture"
    assert gc.isenabled(), "gc must be re-enabled after capture"
    y = g(torch.randn(4, 16, device="cuda", requires_grad=True))
    y.backward(torch.ones_like(y))
    torch.cuda.synchronize()
