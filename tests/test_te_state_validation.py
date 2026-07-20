"""B4 CPU tests for TE/FP8 module-state helpers and documentation."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import is_graph_capturing, make_graphed_callables
from graphed_callables._te_state import (
    _prepare_te_state_for_replay,
    _te_state_modules,
    restore_fp8_tensors,
    save_fp8_tensors,
)


class _Recipe:
    def __init__(self, amax_history_len=2):
        self.amax_history_len = amax_history_len


class _MetaState:
    def __init__(self, value, history_len=2):
        self.scale = torch.tensor([value], dtype=torch.float32)
        self.amax_history = torch.full((history_len, 1), value)


class _Base(torch.nn.Module):
    def __init__(self, recipe, group, value):
        super().__init__()
        self.primary_weights_in_fp8 = True
        self.fp8_meta = {
            "recipe": recipe,
            "fp8_group": group,
            "scaling_fwd": _MetaState(value),
            "scaling_bwd": _MetaState(value + 1),
        }

    def get_fp8_meta_tensors(self):
        return {
            key: [state.scale.clone(), state.amax_history.clone()]
            for key, state in self.fp8_meta.items()
            if key.startswith("scaling_")
        }

    def adjust_amax_history_length(self, length):
        for key in ("scaling_fwd", "scaling_bwd"):
            state = self.fp8_meta[key]
            current = state.amax_history
            if current.shape[0] < length:
                state.amax_history = torch.nn.functional.pad(
                    current, (0, 0, 0, length - current.shape[0])
                )
            else:
                state.amax_history = current[:length].clone()

    def reset_fp8_meta_tensors(self, tensors):
        if tensors is None:
            return
        for key, (scale, history) in tensors.items():
            self.fp8_meta[key].scale.copy_(scale)
            self.fp8_meta[key].amax_history.copy_(history)


class _Basic(torch.nn.Module):
    def __init__(self, recipe, group, value):
        super().__init__()
        self._fp8_metas = {
            "forward": {
                "recipe": recipe,
                "fp8_group": group,
                "scaling_fwd": _MetaState(value),
            },
            "backward": {
                "recipe": recipe,
                "fp8_group": group,
                "scaling_bwd": _MetaState(value + 1),
            },
        }

    def num_quantizers(self, _mode):
        return 1

    def reset_recipe_state(self, *, recipe):
        for fp8_meta in self._fp8_metas.values():
            fp8_meta["recipe"] = recipe

    def _save_fp8_metas(self):
        return {
            mode: {
                key: (state.scale.clone(), state.amax_history.clone())
                for key, state in fp8_meta.items()
                if key.startswith("scaling_")
            }
            for mode, fp8_meta in self._fp8_metas.items()
        }

    def _load_fp8_metas(self, tensors):
        for mode, mode_tensors in tensors.items():
            for key, (scale, history) in mode_tensors.items():
                self._fp8_metas[mode][key].scale.copy_(scale)
                self._fp8_metas[mode][key].amax_history.copy_(history)


class _ZeroQuantizerBasic(_Basic):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self._fp8_metas = None

    def num_quantizers(self, _mode):
        return 0

    def reset_recipe_state(self, *, recipe):
        self._fp8_metas = {}

    def _save_fp8_metas(self):
        return None if self._fp8_metas is None else {}

    def _load_fp8_metas(self, tensors):
        assert (self._fp8_metas is None) == (tensors is None)


class _MissingQuantizerBasic(_ZeroQuantizerBasic):
    def num_quantizers(self, _mode):
        return 1


class _InitializedZeroQuantizerBasic(_ZeroQuantizerBasic):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self._fp8_metas = {"forward": None, "backward": None}

    def reset_recipe_state(self, *, recipe):
        self._fp8_metas = None


class _OperationFuser:
    def __init__(self, *basic_ops):
        self._basic_ops = basic_ops


class _Sequential(torch.nn.Module):
    def __init__(self, *groups):
        super().__init__()
        self._module_groups = groups


class _Manager:
    enabled = True
    recipe = None
    group = None
    registered = []

    @classmethod
    def is_fp8_enabled(cls):
        return cls.enabled

    @classmethod
    def get_fp8_recipe(cls):
        return cls.recipe

    @classmethod
    def get_fp8_group(cls):
        return cls.group

    @classmethod
    def add_fp8_tensors_to_global_buffer(cls, fp8_meta):
        cls.registered.append(fp8_meta)


RUNTIME = SimpleNamespace(
    DelayedScaling=_Recipe,
    TransformerEngineBaseModule=_Base,
    BasicOperation=_Basic,
    Sequential=_Sequential,
    OperationFuser=_OperationFuser,
    FP8GlobalStateManager=_Manager,
)


def _tensor_snapshot(module):
    if isinstance(module, _Base):
        return module.get_fp8_meta_tensors()
    return module._save_fp8_metas()


def _assert_tensor_snapshot(module, expected):
    actual = _tensor_snapshot(module)
    assert actual.keys() == expected.keys()
    for key, tensors in actual.items():
        if isinstance(tensors, dict):
            for meta_key, values in tensors.items():
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(values, expected[key][meta_key])
                )
        else:
            assert all(torch.equal(a, b) for a, b in zip(tensors, expected[key]))


def test_save_restore_preserves_base_and_basic_recipe_group_and_tensors():
    old_recipe = _Recipe(2)
    capture_recipe = _Recipe(4)
    old_group = object()
    base = _Base(old_recipe, old_group, 3)
    basic = _Basic(old_recipe, old_group, 5)
    root = torch.nn.Module()
    root.add_module("base", base)
    root.add_module("basic", basic)
    expected_base = _tensor_snapshot(base)
    expected_basic = _tensor_snapshot(basic)

    saved = save_fp8_tensors((root,), capture_recipe, RUNTIME)
    base.fp8_meta["recipe"] = capture_recipe
    base.fp8_meta["fp8_group"] = object()
    for state in (base.fp8_meta["scaling_fwd"], base.fp8_meta["scaling_bwd"]):
        state.scale.add_(10)
        state.amax_history.add_(10)
    for fp8_meta in basic._fp8_metas.values():
        fp8_meta["fp8_group"] = object()
        for state in fp8_meta.values():
            if isinstance(state, _MetaState):
                state.scale.add_(10)
                state.amax_history.add_(10)

    restore_fp8_tensors((root,), saved, RUNTIME)

    assert base.fp8_meta["recipe"] is old_recipe
    assert base.fp8_meta["fp8_group"] is old_group
    assert all(meta["recipe"] is old_recipe for meta in basic._fp8_metas.values())
    assert all(meta["fp8_group"] is old_group for meta in basic._fp8_metas.values())
    _assert_tensor_snapshot(base, expected_base)
    _assert_tensor_snapshot(basic, expected_basic)


def test_restore_reports_module_tree_size_mismatch():
    root = torch.nn.Module()
    saved = save_fp8_tensors((root,), _Recipe(), RUNTIME)
    root.add_module("late", torch.nn.Identity())
    with pytest.raises(RuntimeError, match="1 module entries.*2"):
        restore_fp8_tensors((root,), saved, RUNTIME)


def test_restore_keeps_zero_quantizer_basic_operation_uninitialized():
    root = torch.nn.Module()
    basic = _ZeroQuantizerBasic()
    root.add_module("bias", basic)
    saved = save_fp8_tensors((root,), _Recipe(), RUNTIME)
    assert basic._fp8_metas == {}

    # Released TE may rebuild a fused group during capture and leave a
    # zero-quantizer Bias operation without FP8 metadata again.
    basic._fp8_metas = None
    restore_fp8_tensors((root,), saved, RUNTIME)

    assert basic._fp8_metas is None


def test_restore_rejects_lost_basic_operation_quantizer_state():
    root = torch.nn.Module()
    basic = _MissingQuantizerBasic()
    root.add_module("linear", basic)
    saved = save_fp8_tensors((root,), _Recipe(), RUNTIME)
    basic._fp8_metas = None

    with pytest.raises(RuntimeError, match="with quantizers lost its FP8 metadata"):
        restore_fp8_tensors((root,), saved, RUNTIME)


def test_restore_recreates_zero_quantizer_mode_container():
    root = torch.nn.Module()
    basic = _InitializedZeroQuantizerBasic()
    root.add_module("bias", basic)
    saved = save_fp8_tensors((root,), _Recipe(), RUNTIME)
    assert basic._fp8_metas is None

    restore_fp8_tensors((root,), saved, RUNTIME)

    assert basic._fp8_metas == {"forward": None, "backward": None}
    assert basic._save_fp8_metas() == {}


def test_te_state_discovery_expands_fused_ops():
    recipe = _Recipe()
    basic = _Basic(recipe, None, 1)
    sequential = _Sequential(_OperationFuser(basic))
    assert _te_state_modules(basic, RUNTIME) == (basic,)
    assert _te_state_modules(sequential, RUNTIME) == (basic,)
    sequential._module_groups = None
    with pytest.raises(RuntimeError, match="initialized by warmup"):
        _te_state_modules(sequential, RUNTIME)


def test_replay_registers_only_forward_visited_state():
    recipe = _Recipe()
    group = object()
    used = _Base(_Recipe(), object(), 1)
    unused = _Base(_Recipe(), object(), 2)
    basic = _Basic(_Recipe(), object(), 3)
    _Manager.recipe = recipe
    _Manager.group = group
    _Manager.registered = []

    _prepare_te_state_for_replay({used, basic}, RUNTIME)

    assert any(meta is used.fp8_meta for meta in _Manager.registered)
    assert all(meta is not unused.fp8_meta for meta in _Manager.registered)
    assert any(
        meta is basic._fp8_metas["forward"] for meta in _Manager.registered
    )
    assert any(
        meta is basic._fp8_metas["backward"] for meta in _Manager.registered
    )
    assert used.fp8_meta["recipe"] is recipe
    assert used.fp8_meta["fp8_group"] is group


def test_b4_behavior_is_documented_without_new_public_arguments():
    signature = inspect.signature(make_graphed_callables)
    assert "fp8_state" not in signature.parameters
    docstring = inspect.getdoc(make_graphed_callables)
    assert "TE/FP8 module state" in docstring
    assert "actually participated in that invocation's forward pass" in docstring


def _install_loaded_te_boundary(monkeypatch):
    import graphed_callables._te as adapter

    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch",
        ModuleType("transformer_engine.pytorch"),
    )
    monkeypatch.setattr(adapter, "compatible_te_is_loaded", lambda: True)
    monkeypatch.setattr(adapter, "require_te_graph", lambda _feature: RUNTIME)
    rng_runtime = SimpleNamespace(
        graph_safe_rng_available=lambda: False,
    )
    monkeypatch.setattr(adapter, "require_te_rng", lambda _feature: rng_runtime)


def test_loaded_te_does_not_turn_plain_callable_into_a_module_requirement(monkeypatch):
    _install_loaded_te_boundary(monkeypatch)
    saved_modules = []
    restored_modules = []
    sentinel = object()

    def save(modules, recipe, runtime):
        saved_modules.append((modules, recipe, runtime))
        return None

    def restore(modules, state, runtime):
        restored_modules.append((modules, state, runtime))

    monkeypatch.setattr(graph_module, "save_fp8_tensors", save)
    monkeypatch.setattr(graph_module, "restore_fp8_tensors", restore)
    monkeypatch.setattr(graph_module, "_make_graphed_callables", lambda *_args, **_kwargs: sentinel)

    def plain(value):
        return value

    result = make_graphed_callables(plain, (torch.ones(1),))

    assert result is sentinel
    assert saved_modules == [((), None, RUNTIME)]
    assert restored_modules == [((), None, RUNTIME)]
    assert not is_graph_capturing()


def test_public_wrapper_restores_te_state_after_capture_failure(monkeypatch):
    _install_loaded_te_boundary(monkeypatch)
    module = torch.nn.Identity()
    saved_state = [object()]
    restored = []

    monkeypatch.setattr(
        graph_module,
        "save_fp8_tensors",
        lambda modules, recipe, runtime: saved_state,
    )
    monkeypatch.setattr(
        graph_module,
        "restore_fp8_tensors",
        lambda modules, state, runtime: restored.append((modules, state, runtime)),
    )

    def fail_capture(*_args, **_kwargs):
        raise RuntimeError("synthetic B4 capture failure")

    monkeypatch.setattr(graph_module, "_make_graphed_callables", fail_capture)

    with pytest.raises(RuntimeError, match="synthetic B4 capture failure"):
        make_graphed_callables(module, (torch.ones(1),))

    assert restored == [((module,), saved_state, RUNTIME)]
    assert not is_graph_capturing()
