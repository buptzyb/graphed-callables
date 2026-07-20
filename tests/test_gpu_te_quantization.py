"""B2 GPU tests for official TE v2.16 quantization graph controls."""

import contextlib

import pytest
import torch

from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _te_runtime_or_skip():
    from graphed_callables._te import require_te, require_te_quantization

    try:
        te = require_te("B2 official TE quantization tests")
        quantization = require_te_quantization(
            "B2 official TE quantization tests"
        )
    except RuntimeError as error:
        pytest.skip(str(error))
    return te, quantization


def _te_linear(te):
    return te.Linear(
        16,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
    ).cuda()


def _capture_and_run(helper, mode):
    te, quantization = _te_runtime_or_skip()
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    torch.manual_seed(1234)
    module = _te_linear(te)
    original_call = type(module).__call__
    sample = torch.randn(
        16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    enabled = mode.startswith("fp8")
    calibrating = mode == "calibration"
    recipe = (
        quantization.get_default_fp8_recipe()
        if mode in {"fp8_explicit", "calibration"}
        else None
    )
    graphed = helper(
        module,
        (sample,),
        num_warmup_iters=2,
        enabled=enabled,
        calibrating=calibrating,
        recipe=recipe,
    )
    assert type(module).__call__ is original_call
    assert manager.is_fp8_enabled() is False
    assert manager.is_fp8_calibration() is False

    torch.manual_seed(7)
    value = torch.randn_like(sample, requires_grad=True)
    grad_output = torch.randn_like(sample)
    with quantization.autocast(
        enabled=enabled,
        calibrating=calibrating,
        recipe=recipe,
    ):
        output = graphed(value)
    output.backward(grad_output)
    torch.cuda.synchronize()
    result = (
        output.detach().clone(),
        value.grad.detach().clone(),
        module.weight.grad.detach().clone(),
    )
    graphed.reset()
    manager.reset()
    return result


@cuda_only
@pytest.mark.parametrize(
    "mode", ("bf16", "fp8_default", "fp8_explicit", "calibration")
)
def test_te_linear_matches_released_te_helper(mode):
    te, _ = _te_runtime_or_skip()
    ours = _capture_and_run(make_graphed_callables, mode)
    native = _capture_and_run(te.make_graphed_callables, mode)
    for actual, expected in zip(ours, native):
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@cuda_only
def test_per_module_enable_default_recipe_group_and_call_restore(monkeypatch):
    _, quantization = _te_runtime_or_skip()
    modules = (torch.nn.Linear(16, 16).cuda(), torch.nn.Linear(16, 16).cuda())
    samples = tuple(
        (torch.randn(4, 16, device="cuda", requires_grad=True),)
        for _ in modules
    )
    original_call = torch.nn.Linear.__call__
    default_recipe = object()
    reduction_group = object()
    records = []
    monkeypatch.setattr(
        quantization,
        "get_default_fp8_recipe",
        lambda: default_recipe,
    )

    @contextlib.contextmanager
    def record_autocast(**kwargs):
        records.append(kwargs)
        yield

    monkeypatch.setattr(quantization, "autocast", record_autocast)
    graphed = make_graphed_callables(
        modules,
        samples,
        num_warmup_iters=1,
        enabled=(True, False),
        amax_reduction_group=reduction_group,
    )

    assert torch.nn.Linear.__call__ is original_call
    assert records
    assert {record["recipe"] for record in records} == {default_recipe}
    assert {
        record["amax_reduction_group"] for record in records
    } == {reduction_group}
    assert all(record["enabled"] is True for record in records[::2])
    assert all(record["enabled"] is False for record in records[1::2])
    assert all(record["_graph"] is True for record in records)
    for invocation in graphed:
        invocation.reset()


@cuda_only
def test_autocast_and_module_call_are_restored_after_capture_error():
    _, quantization = _te_runtime_or_skip()
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    module = torch.nn.Linear(16, 16).cuda()
    original_call = type(module).__call__
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(TypeError, match="single callable.*dict"):
        make_graphed_callables(
            module,
            (sample,),
            sample_kwargs=(),
            enabled=False,
        )
    assert type(module).__call__ is original_call
    assert manager.is_fp8_enabled() is False
    assert manager.is_fp8_calibration() is False


@cuda_only
def test_cached_quantized_weight_replay_control_and_amax_update(monkeypatch):
    te, quantization = _te_runtime_or_skip()
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    module = _te_linear(te)
    sample = torch.randn(
        16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    graphed = make_graphed_callables(
        module,
        (sample,),
        enabled=True,
        cache_quantized_params=True,
    )
    original_reduce = manager.reduce_and_update_fp8_tensors
    reductions = []

    def record_reduce(cls, *args, **kwargs):
        reductions.append(kwargs.get("forward", args[0] if args else True))
        return original_reduce(*args, **kwargs)

    monkeypatch.setattr(
        manager,
        "reduce_and_update_fp8_tensors",
        classmethod(record_reduce),
    )

    value = torch.randn_like(sample, requires_grad=True)
    with quantization.autocast(enabled=True):
        with pytest.raises(ValueError, match="is_first_microbatch.*boolean"):
            graphed(value)
        with pytest.raises(ValueError, match="is_first_microbatch.*boolean"):
            graphed(value, is_first_microbatch="yes")

    reductions.clear()
    with quantization.autocast(enabled=True):
        first_output = graphed(value, is_first_microbatch=True)
    assert (
        manager.quantization_state.skip_fp8_weight_update_tensor.item() == 0
    )
    first_output.sum().backward()
    assert False in reductions

    second_value = torch.randn_like(sample, requires_grad=True)
    with quantization.autocast(enabled=True):
        second_output = graphed(
            second_value, is_first_microbatch=False
        )
    assert (
        manager.quantization_state.skip_fp8_weight_update_tensor.item() == 1
    )
    second_output.sum().backward()
    graphed.reset()
    manager.reset()
