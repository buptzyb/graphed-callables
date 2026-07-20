"""B4 GPU tests for official TE 2.19 module-state preservation."""

import gc
import weakref

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _te_state_runtime_or_skip():
    from graphed_callables._te import (
        require_te,
        require_te_graph,
        require_te_quantization,
    )

    try:
        te = require_te("B4 official TE module-state tests")
        graph = require_te_graph("B4 official TE module-state tests")
        quantization = require_te_quantization(
            "B4 official TE module-state tests"
        )
    except RuntimeError as error:
        pytest.skip(str(error))
    return te, graph, quantization


def _clone_tensor_tree(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_tensor_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_clone_tensor_tree(item) for item in value)
    return value


def _assert_tensor_tree_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tensor_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_tensor_tree_equal(actual_item, expected_item)


@cuda_only
def test_te_base_module_capture_restores_recipe_group_scale_and_amax():
    te, _, quantization = _te_state_runtime_or_skip()
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    recipe = quantization.get_default_fp8_recipe()
    module = te.Linear(
        16,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
    ).cuda()
    sample = torch.randn(
        16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    with quantization.autocast(enabled=True, recipe=recipe):
        module(sample).sum().backward()
    module.zero_grad(set_to_none=True)
    before_tensors = _clone_tensor_tree(module.get_fp8_meta_tensors())
    before_recipe = module.fp8_meta["recipe"]
    before_group = module.fp8_meta["fp8_group"]

    graphed = make_graphed_callables(
        module,
        (sample,),
        num_warmup_iters=2,
        enabled=True,
        recipe=recipe,
    )
    try:
        assert module.fp8_meta["recipe"] is before_recipe
        assert module.fp8_meta["fp8_group"] is before_group
        _assert_tensor_tree_equal(module.get_fp8_meta_tensors(), before_tensors)
    finally:
        graphed.reset()
        manager.reset()


@cuda_only
def test_basic_operation_capture_restores_recipe_group_and_meta_tensors():
    te, graph, quantization = _te_state_runtime_or_skip()
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    recipe = quantization.get_default_fp8_recipe()
    module = te.ops.Sequential(
        te.ops.Linear(16, 16, dtype=torch.bfloat16),
    ).cuda()
    sample = torch.randn(
        16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    with quantization.autocast(enabled=True, recipe=recipe):
        module(sample).sum().backward()
    module.zero_grad(set_to_none=True)
    basic_ops = [
        child
        for child in module.modules()
        if isinstance(child, graph.BasicOperation)
    ]
    assert basic_ops
    before = [
        (
            _clone_tensor_tree(operation._save_fp8_metas()),
            {
                mode: (meta["recipe"], meta["fp8_group"])
                for mode, meta in operation._fp8_metas.items()
                if meta is not None
            },
        )
        for operation in basic_ops
    ]

    graphed = make_graphed_callables(
        module,
        (sample,),
        num_warmup_iters=2,
        enabled=True,
        recipe=recipe,
    )
    try:
        for operation, (expected_tensors, expected_metadata) in zip(
            basic_ops, before
        ):
            _assert_tensor_tree_equal(
                operation._save_fp8_metas(), expected_tensors
            )
            for mode, (expected_recipe, expected_group) in expected_metadata.items():
                assert operation._fp8_metas[mode]["recipe"] is expected_recipe
                assert operation._fp8_metas[mode]["fp8_group"] is expected_group
    finally:
        graphed.reset()
        manager.reset()


@cuda_only
def test_replay_registers_only_te_submodules_that_ran_in_forward(monkeypatch):
    te, _, quantization = _te_state_runtime_or_skip()
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    recipe = quantization.get_default_fp8_recipe()

    class Conditional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = te.Linear(16, 16, bias=False, params_dtype=torch.bfloat16)
            self.unused = te.Linear(16, 16, bias=False, params_dtype=torch.bfloat16)

        def forward(self, value):
            return self.used(value)

    module = Conditional().cuda()
    sample = torch.randn(
        16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    graphed = make_graphed_callables(
        module,
        (sample,),
        num_warmup_iters=2,
        enabled=True,
        recipe=recipe,
    )
    registrations = []
    original_add = manager.add_fp8_tensors_to_global_buffer

    def record_add(cls, fp8_meta):
        registrations.append(fp8_meta)
        return original_add(fp8_meta)

    monkeypatch.setattr(
        manager,
        "add_fp8_tensors_to_global_buffer",
        classmethod(record_add),
    )
    try:
        value = torch.randn_like(sample, requires_grad=True)
        with quantization.autocast(enabled=True, recipe=recipe):
            graphed(value)
        assert any(meta is module.used.fp8_meta for meta in registrations)
        assert all(meta is not module.unused.fp8_meta for meta in registrations)
    finally:
        graphed.reset()
        manager.reset()


@cuda_only
def test_reset_releases_participating_module_references(monkeypatch):
    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(16, 16)

        def forward(self, value):
            return self.used(value)

    module = Parent().cuda()
    sample = torch.randn(16, 16, device="cuda", requires_grad=True)
    used_ref = weakref.ref(module.used)
    monkeypatch.setattr(
        graph_module,
        "_te_state_modules",
        lambda candidate, _runtime: (candidate,)
        if candidate is module.used
        else (),
    )
    graphed = make_graphed_callables(
        (module,),
        ((sample,),),
        _order=[1, -1],
        _num_layers_per_chunk=[1],
    )[0]

    del module.used
    gc.collect()
    assert used_ref() is not None

    graphed.reset()
    gc.collect()
    assert used_ref() is None


@cuda_only
def test_b4_composes_with_order_reuse_stream_reset_and_backward_dw():
    te, _, quantization = _te_state_runtime_or_skip()
    from graphed_callables._te import require_te_rng

    rng_runtime = require_te_rng("B4 combined TE state test")
    manager = quantization.FP8GlobalStateManager
    manager.reset()
    rng_runtime.set_all_rng_states({})
    tracker = rng_runtime.CudaRNGStatesTracker()
    tracker.add("model-parallel-rng", 2345)
    generators = (
        torch.cuda.default_generators[torch.cuda.current_device()],
        *rng_runtime.get_all_rng_states().values(),
    )
    recipe = quantization.get_default_fp8_recipe()
    module = te.Linear(
        16,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        delay_wgrad_compute=True,
    ).cuda()
    sample = torch.randn(
        16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    rng_states_before = tuple(
        generator.get_state().clone() for generator in generators
    )
    graphed = None
    try:
        graphed = make_graphed_callables(
            (module,),
            ((sample,),),
            num_warmup_iters=2,
            enabled=(True,),
            recipe=recipe,
            cache_quantized_params=True,
            _order=[1, -1, -1.5],
            _num_layers_per_chunk=[1],
            _reuse_graph_input_output_buffers=True,
        )[0]
        assert all(
            torch.equal(generator.get_state(), expected)
            for generator, expected in zip(generators, rng_states_before)
        )
        value = torch.randn_like(sample, requires_grad=True)
        with quantization.autocast(enabled=True, recipe=recipe):
            output = graphed(
                value,
                is_first_microbatch=True,
                cuda_graph_stream=torch.cuda.Stream(),
            )
        output.sum().backward()
        graphed.backward_dw()
        torch.cuda.synchronize()
    finally:
        if graphed is not None:
            graphed.reset()
        rng_runtime.set_all_rng_states({})
        manager.reset()
    with pytest.raises(RuntimeError):
        graphed.backward_dw()
