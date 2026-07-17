"""C14 GPU tests for TE-style static-buffer and lifetime reuse."""

import copy
import gc
import os
import pathlib
import subprocess
import sys
import weakref

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDER_1X4 = [1, -1, 1, -1, 1, -1, 1, -1]
ORDER_2X3 = [1, 2, 1, 2, -2, -1, 1, 2, -2, -1, -2, -1]
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _module(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU()).cuda()


def _samples(count):
    return tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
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

    assert torch.equal(samples[0][0], second_value)
    assert torch.equal(samples[1][0], second_sample_before)


@cuda_only
def test_capture_releases_weak_refed_outputs_after_backward():
    """Capture locals do not retain graph outputs past their last consumer."""

    class OutputLifetimeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.previous_capture_output = None

        def forward(self, value):
            if (
                torch.cuda.is_current_stream_capturing()
                and self.previous_capture_output is not None
            ):
                assert self.previous_capture_output() is None
            output = value * 2
            if torch.cuda.is_current_stream_capturing():
                self.previous_capture_output = weakref.ref(output)
            return output

    module = OutputLifetimeModule().cuda()
    make_graphed_callables(
        (module,),
        _samples(2),
        _order=[1, -1, 1, -1],
        _num_layers_per_chunk=[1],
        _reuse_graph_input_output_buffers=True,
    )
    assert module.previous_capture_output is not None
    assert module.previous_capture_output() is None


@cuda_only
def test_reuse_preserves_explicit_generator_sequence():
    class GeneratorNoise(torch.nn.Module):
        def __init__(self, generator):
            super().__init__()
            self.generator = generator

        def forward(self, value):
            noise = torch.rand(
                value.shape,
                dtype=value.dtype,
                device=value.device,
                generator=self.generator,
            )
            return value * noise

    generator = torch.Generator(device="cuda").manual_seed(31415)
    initial_state = generator.get_state().clone()
    module = GeneratorNoise(generator).cuda()
    samples = _samples(2)
    graphed = make_graphed_callables(
        (module,),
        samples,
        _order=[1, -1, 1, -1],
        _reuse_graph_input_output_buffers=True,
        extra_generators=(generator,),
    )
    assert torch.equal(generator.get_state(), initial_state)

    eager_generator = torch.Generator(device="cuda")
    eager_generator.set_state(initial_state)
    eager_module = GeneratorNoise(eager_generator).cuda()
    for invocation in graphed:
        value = torch.randn(4, 16, device="cuda", requires_grad=True)
        eager_value = value.detach().clone().requires_grad_(True)
        output = invocation(value)
        eager_output = eager_module(eager_value)
        grad_output = torch.randn_like(output)
        output.backward(grad_output)
        eager_output.backward(grad_output)
        assert torch.equal(output, eager_output)
        assert torch.equal(value.grad, eager_value.grad)
    assert torch.equal(generator.get_state(), eager_generator.get_state())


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
                "scale": torch.randn(4, 16, device="cuda", requires_grad=True),
                "bias": torch.randn(4, 16, device="cuda", requires_grad=True),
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
        output = invocation(value, payload={"scale": scale, "bias": bias})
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


def _run_interleaved(*, with_graph, reuse=False, clone=True):
    torch.manual_seed(4321)
    modules = (_module(11), _module(12))
    forwards = None
    if with_graph:
        forwards = make_graphed_callables(
            modules,
            _samples(6),
            _order=ORDER_2X3,
            _reuse_graph_input_output_buffers=reuse,
            clone_param_grads_on_return=clone,
        )

    parameters = tuple(
        parameter for module in modules for parameter in module.parameters()
    )
    # TE's clone=False contract requires caller-owned accumulation buffers.
    # Use the same policy for eager and both graph modes so the comparison is
    # about captured gradients rather than AccumulateGrad storage ownership.
    for parameter in parameters:
        parameter.grad = torch.empty_like(parameter)
    optimizer = torch.optim.SGD(parameters, lr=0.01)
    snapshots = {}
    input_grad_snapshots = {}
    for iteration in range(3):
        optimizer.zero_grad(set_to_none=False)
        torch.manual_seed(9000 + iteration)
        inputs = {
            (chunk, microbatch): torch.randn(
                4, 16, device="cuda", requires_grad=True
            )
            for chunk in range(2)
            for microbatch in range(3)
        }
        grad_outputs = {
            key: torch.randn(4, 16, device="cuda") for key in inputs
        }
        outputs = {}
        fwd_idx = [0, 0]
        bwd_idx = [0, 0]
        for chunk_id in ORDER_2X3:
            chunk = abs(chunk_id) - 1
            if chunk_id > 0:
                microbatch = fwd_idx[chunk]
                forward = (
                    forwards[chunk * 3 + microbatch]
                    if forwards is not None
                    else modules[chunk]
                )
                output = forward(inputs[chunk, microbatch])
                outputs[chunk, microbatch] = output
                snapshots[iteration, chunk, microbatch] = output.detach().clone()
                fwd_idx[chunk] += 1
            else:
                microbatch = bwd_idx[chunk]
                outputs[chunk, microbatch].backward(
                    grad_outputs[chunk, microbatch]
                )
                # Reused activation-gradient buffers are valid at this schedule
                # boundary and may be recycled by a later backward step.
                input_grad_snapshots[
                    iteration, chunk, microbatch
                ] = inputs[chunk, microbatch].grad.detach().clone()
                bwd_idx[chunk] += 1
        optimizer.step()

    weights = tuple(
        parameter.detach().clone()
        for module in modules
        for parameter in module.parameters()
    )
    return snapshots, weights, input_grad_snapshots


@cuda_only
@pytest.mark.parametrize("clone", [True, False])
def test_reuse_interleaved_schedule_matches_eager_with_clone_policy(clone):
    eager = _run_interleaved(with_graph=False)
    graphed = _run_interleaved(with_graph=True, reuse=True, clone=clone)
    for eager_values, graph_values in zip(eager, graphed):
        if isinstance(eager_values, dict):
            assert eager_values.keys() == graph_values.keys()
            for key in eager_values:
                assert torch.equal(eager_values[key], graph_values[key])
        else:
            for eager_value, graph_value in zip(eager_values, graph_values):
                assert torch.equal(eager_value, graph_value)


@cuda_only
def test_reuse_filters_unused_parameter_without_spurious_hook():
    class PartiallyUsed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Parameter(torch.ones(16, device="cuda"))
            self.unused = torch.nn.Parameter(torch.ones(16, device="cuda"))

        def forward(self, value):
            return value * self.used

    module = PartiallyUsed()
    seen = []
    handle = module.unused.register_hook(lambda grad: seen.append(grad))
    try:
        graphed = make_graphed_callables(
            (module,),
            _samples(2),
            _order=[1, -1, 1, -1],
            _reuse_graph_input_output_buffers=True,
        )
        for invocation in graphed:
            value = torch.randn(4, 16, device="cuda", requires_grad=True)
            invocation(value).sum().backward()
        assert seen == []
        assert module.unused.grad is None
    finally:
        handle.remove()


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
    assert len(graphed) == 8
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
    without_reuse = _isolated_captured_memory(False)
    with_reuse = _isolated_captured_memory(True)
    assert with_reuse < without_reuse, (
        f"expected memory reduction: reuse={with_reuse}, "
        f"without_reuse={without_reuse}"
    )
