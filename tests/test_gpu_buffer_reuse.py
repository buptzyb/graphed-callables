"""C12 GPU tests for TE-style static buffer and lifetime reuse."""

import copy
import gc
import os
import pathlib
import subprocess
import sys

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDER_1X4 = [1, -1, 1, -1, 1, -1, 1, -1]
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _module(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.GELU()
    ).cuda()


def _samples(count):
    return tuple(
        (
            torch.randn(
                4, 16, device="cuda", requires_grad=True
            ),
        )
        for _ in range(count)
    )


@cuda_only
def test_reuse_numerics_match_eager():
    module = _module(1)
    eager_module = copy.deepcopy(module)
    graphed = make_graphed_callables(
        (module,),
        _samples(4),
        _order=ORDER_1X4,
        _reuse_graph_input_output_buffers=True,
    )

    torch.manual_seed(7)
    for invocation in graphed:
        value = torch.randn(4, 16, device="cuda", requires_grad=True)
        eager_value = value.detach().clone().requires_grad_(True)
        output = invocation(value)
        eager_output = eager_module(eager_value)
        assert torch.equal(output, eager_output)
        output.backward(torch.full_like(output, 0.5))
        eager_output.backward(torch.full_like(eager_output, 0.5))
        assert torch.equal(value.grad, eager_value.grad)

    for parameter, eager_parameter in zip(
        module.parameters(), eager_module.parameters()
    ):
        assert torch.equal(parameter.grad, eager_parameter.grad)


@cuda_only
def test_later_invocation_reuses_consumed_static_input():
    module = _module(1)
    samples = _samples(2)
    second_sample_before = samples[1][0].detach().clone()
    graphed = make_graphed_callables(
        (module,),
        samples,
        _order=[1, -1, 1, -1],
        _reuse_graph_input_output_buffers=True,
    )

    first_value = torch.randn_like(samples[0][0], requires_grad=True)
    first_output = graphed[0](first_value)
    first_output.sum().backward()
    second_value = torch.randn_like(samples[0][0], requires_grad=True)
    graphed[1](second_value)

    # Invocation 1 was canonicalized onto invocation 0's consumed input
    # storage. Its original sample remains untouched and is no longer static.
    assert torch.equal(samples[0][0], second_value)
    assert torch.equal(samples[1][0], second_sample_before)


@cuda_only
def test_grad_output_buffers_are_deduplicated(monkeypatch):
    real_empty_like = torch.empty_like
    calls = []

    def counted_empty_like(value, *args, **kwargs):
        result = real_empty_like(value, *args, **kwargs)
        if value.shape == (4, 16) and value.requires_grad:
            calls.append(result)
        return result

    monkeypatch.setattr(torch, "empty_like", counted_empty_like)

    def count_allocations(reuse):
        calls.clear()
        make_graphed_callables(
            (_module(1),),
            _samples(3),
            num_warmup_iters=1,
            _order=[1, -1] * 3,
            _reuse_graph_input_output_buffers=reuse,
        )
        return len(calls)

    without_reuse = count_allocations(False)
    with_reuse = count_allocations(True)
    # Three warmup grad outputs exist in both cases. Capture allocates three
    # static grad outputs without reuse and one shared buffer with reuse.
    assert without_reuse == 6
    assert with_reuse == 4


@cuda_only
def test_grad_output_dedup_preserves_flattened_none_slots():
    class FirstSlot(torch.nn.Module):
        def forward(self, value):
            return value.square(), None

    class SecondSlot(torch.nn.Module):
        def forward(self, value):
            return None, value.square()

    modules = (FirstSlot().cuda(), SecondSlot().cuda())
    graphed = make_graphed_callables(
        modules,
        _samples(2),
        _order=[1, 2, -2, -1],
        _reuse_graph_input_output_buffers=True,
    )
    first_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    second_value = torch.randn(4, 16, device="cuda", requires_grad=True)
    first_output = graphed[0](first_value)
    second_output = graphed[1](second_value)
    first_output[0].sum().backward()
    second_output[1].sum().backward()
    assert first_value.grad is not None
    assert second_value.grad is not None


@cuda_only
def test_reuse_supports_nested_keyword_pytrees():
    class Affine(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value, payload):
            return self.linear(value) * payload["scale"] + payload["bias"]

    torch.manual_seed(1234)
    module = Affine().cuda()
    eager_module = copy.deepcopy(module)
    sample_kwargs = tuple(
        {
            "payload": {
                "scale": torch.randn(
                    4, 16, device="cuda", requires_grad=True
                ),
                "bias": torch.randn(
                    4, 16, device="cuda", requires_grad=True
                ),
            }
        }
        for _ in range(2)
    )
    graphed = make_graphed_callables(
        (module,),
        _samples(2),
        sample_kwargs=sample_kwargs,
        _order=[1, -1, 1, -1],
        _reuse_graph_input_output_buffers=True,
    )

    for invocation in graphed:
        value = torch.randn(4, 16, device="cuda", requires_grad=True)
        scale = torch.randn(4, 16, device="cuda", requires_grad=True)
        bias = torch.randn(4, 16, device="cuda", requires_grad=True)
        eager_value = value.detach().clone().requires_grad_(True)
        eager_scale = scale.detach().clone().requires_grad_(True)
        eager_bias = bias.detach().clone().requires_grad_(True)
        output = invocation(
            value, payload={"scale": scale, "bias": bias}
        )
        eager_output = eager_module(
            eager_value,
            payload={"scale": eager_scale, "bias": eager_bias},
        )
        output.sum().backward()
        eager_output.sum().backward()
        assert torch.equal(output, eager_output)
        assert torch.equal(value.grad, eager_value.grad)
        assert torch.equal(scale.grad, eager_scale.grad)
        assert torch.equal(bias.grad, eager_bias.grad)


@cuda_only
def test_reuse_multichunk_pipeline_matches_eager():
    first, second = _module(1), _module(2)
    eager_first, eager_second = copy.deepcopy(first), copy.deepcopy(second)
    graphed = make_graphed_callables(
        (first, second),
        _samples(4),
        _order=[1, 2, -2, -1, 1, 2, -2, -1],
        _reuse_graph_input_output_buffers=True,
    )

    for microbatch in range(2):
        value = torch.randn(4, 16, device="cuda", requires_grad=True)
        eager_value = value.detach().clone().requires_grad_(True)
        hidden = graphed[microbatch](value)
        output = graphed[2 + microbatch](hidden)
        output_snapshot = output.detach().clone()
        output.sum().backward()
        grad_snapshot = value.grad.detach().clone()

        eager_output = eager_second(eager_first(eager_value))
        eager_output.sum().backward()
        assert torch.equal(output_snapshot, eager_output)
        assert torch.equal(grad_snapshot, eager_value.grad)

    for module, eager_module in (
        (first, eager_first),
        (second, eager_second),
    ):
        for parameter, eager_parameter in zip(
            module.parameters(), eager_module.parameters()
        ):
            assert torch.equal(parameter.grad, eager_parameter.grad)


def _captured_memory(reuse):
    """Measure one mode while its returned graph wrappers remain alive."""
    gc.collect()
    torch.cuda.empty_cache()
    module = _module(1)
    before = torch.cuda.memory_allocated()
    graphed = make_graphed_callables(
        (module,),
        _samples(8),
        _order=[1, -1] * 8,
        _reuse_graph_input_output_buffers=reuse,
    )
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() - before
    assert len(graphed) == 8  # Keep every graph alive through the sample.
    return allocated


def _isolated_captured_memory(reuse):
    """Give each graph-pool mode a fresh Python and CUDA allocator context."""
    code = (
        "import runpy\n"
        f"namespace = runpy.run_path({str(pathlib.Path(__file__).resolve())!r})\n"
        f"value = namespace['_captured_memory']({reuse!r})\n"
        "print(f'GRAPHED_CALLABLES_MEMORY={value}')\n"
    )
    pythonpath = os.pathsep.join(
        path
        for path in (str(ROOT / "src"), os.environ.get("PYTHONPATH"))
        if path
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    marker = "GRAPHED_CALLABLES_MEMORY="
    measurements = [
        int(line.removeprefix(marker))
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]
    assert len(measurements) == 1, completed.stdout
    return measurements[0]


@cuda_only
def test_reuse_reduces_live_cuda_memory():
    # CUDA graph-private pools survive empty_cache() and make sequential
    # in-process deltas depend on prior tests. Compare fresh contexts instead.
    without_reuse = _isolated_captured_memory(False)
    with_reuse = _isolated_captured_memory(True)
    assert with_reuse < without_reuse, (
        f"expected memory reduction: reuse={with_reuse}, "
        f"without_reuse={without_reuse}"
    )


@cuda_only
def test_parameter_usage_must_be_stable_across_full_warmup_schedules():
    class AlternatingParameter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.ones(16, device="cuda"))
            self.second = torch.nn.Parameter(torch.ones(16, device="cuda"))
            self.forward_count = 0

        def forward(self, value):
            parameter = self.first if self.forward_count == 0 else self.second
            self.forward_count += 1
            return value * parameter

    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="parameter set used by warmup changed"):
        make_graphed_callables(
            AlternatingParameter(),
            (sample,),
            num_warmup_iters=2,
        )
