"""C5 CPU-tier validation and public-surface tests."""

import contextlib
import gc
import inspect

import pytest
import torch

import graphed_callables
import graphed_callables.graph as graph_module
from graphed_callables import (
    is_graph_capturing,
    make_graphed_callables,
    set_capture_end,
    set_capture_start,
)


def test_first_five_signature_parameters_match_torch_native():
    ours = inspect.signature(make_graphed_callables)
    native = inspect.signature(torch.cuda.make_graphed_callables)
    native_parameters = list(native.parameters.values())
    ours_parameters = list(ours.parameters.values())[: len(native_parameters)]
    assert [(p.name, p.default, p.kind) for p in ours_parameters] == [
        (p.name, p.default, p.kind) for p in native.parameters.values()
    ]
    assert [parameter.name for parameter in list(ours.parameters.values())[5:]] == [
        "sample_kwargs",
        "enabled",
        "calibrating",
        "recipe",
        "amax_reduction_group",
        "cache_quantized_params",
        "_order",
        "_num_layers_per_chunk",
        "retain_graph_in_backward",
        "_reuse_graph_input_output_buffers",
        "clone_param_grads_on_return",
        "extra_generators",
        "pre_warmup_hook",
        "post_warmup_hook",
        "capture_time_hooks",
    ]


def test_public_docstring_extends_the_pytorch_baseline_docstring():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    assert "Arguments:" in doc
    assert "sample_kwargs" in doc
    assert "retain_graph_in_backward" in doc
    assert "extra_generators" in doc
    assert "_reuse_graph_input_output_buffers" in doc
    assert "pre_warmup_hook" in doc
    assert "post_warmup_hook" in doc
    assert "capture_time_hooks" in doc
    assert make_graphed_callables.__doc__ is not graph_module._make_graphed_callables.__doc__
    assert graph_module._make_graphed_callables.__doc__.startswith("Internal implementation")


def test_preregistered_module_hooks_rejected_before_cuda():
    lin = torch.nn.Linear(4, 4)
    lin.register_forward_hook(lambda module, inputs, output: None)
    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="must not have hooks"):
        make_graphed_callables(lin, (x,))


def test_trainable_buffer_rejected_before_cuda():
    class ModuleWithTrainableBuffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buffer", torch.zeros(4).requires_grad_(True))

        def forward(self, x):
            return x + self.buffer

    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="only parameters may be trainable"):
        make_graphed_callables(ModuleWithTrainableBuffer(), (x,))


def test_non_tensor_sample_args_rejected_before_cuda():
    lin = torch.nn.Linear(4, 4)
    with pytest.raises(AssertionError, match="only Tensors"):
        make_graphed_callables(lin, (torch.randn(2, 4), 7))


@pytest.mark.parametrize(
    "reserved_key",
    ("cuda_graph_stream", "cuda_graph_event", "is_first_microbatch"),
)
def test_sample_kwargs_reject_replay_control_names(reserved_key):
    module = torch.nn.Linear(4, 4)
    sample = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(ValueError, match="reserved replay-control keys"):
        make_graphed_callables(
            module,
            (sample,),
            sample_kwargs={reserved_key: sample},
        )


def test_capture_state_helpers_are_public():
    set_capture_end()
    assert not is_graph_capturing()
    set_capture_start()
    assert is_graph_capturing()
    set_capture_end()
    assert not is_graph_capturing()


def test_public_wrapper_marks_internal_call_as_capturing(monkeypatch):
    sentinel = object()
    observed = []

    def fake_make(*args, **kwargs):
        observed.append(is_graph_capturing())
        return sentinel

    set_capture_end()
    monkeypatch.setattr(graph_module, "_make_graphed_callables", fake_make)
    assert make_graphed_callables(lambda: None, ()) is sentinel
    assert observed == [True]
    assert not is_graph_capturing()


def test_public_wrapper_restores_capture_state_after_exception(monkeypatch):
    def fail_make(*args, **kwargs):
        assert is_graph_capturing()
        raise RuntimeError("capture setup failed")

    set_capture_end()
    monkeypatch.setattr(graph_module, "_make_graphed_callables", fail_make)
    with pytest.raises(RuntimeError, match="capture setup failed"):
        make_graphed_callables(lambda: None, ())
    assert not is_graph_capturing()


def test_graph_context_disables_and_restores_automatic_gc(monkeypatch):
    observations = []

    @contextlib.contextmanager
    def fake_cuda_graph(*args, **kwargs):
        observations.append(("enter", gc.isenabled()))
        yield
        observations.append(("exit", gc.isenabled()))

    monkeypatch.setattr(torch.cuda, "graph", fake_cuda_graph)
    gc.enable()
    with graph_module._graph_context_wrapper(object()):
        observations.append(("body", gc.isenabled()))
    assert observations == [("enter", False), ("body", False), ("exit", False)]
    assert gc.isenabled()


def test_graph_context_restores_gc_after_exception(monkeypatch):
    @contextlib.contextmanager
    def fake_cuda_graph(*args, **kwargs):
        assert not gc.isenabled()
        yield
        raise RuntimeError("capture failed")

    monkeypatch.setattr(torch.cuda, "graph", fake_cuda_graph)
    gc.enable()
    with pytest.raises(RuntimeError, match="capture failed"):
        with graph_module._graph_context_wrapper(object()):
            pass
    assert gc.isenabled()


def test_graph_context_preserves_pre_disabled_gc(monkeypatch):
    @contextlib.contextmanager
    def fake_cuda_graph(*args, **kwargs):
        assert not gc.isenabled()
        yield

    monkeypatch.setattr(torch.cuda, "graph", fake_cuda_graph)
    gc.disable()
    try:
        with graph_module._graph_context_wrapper(object()):
            assert not gc.isenabled()
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_c4_public_api_contains_capture_state_runtime():
    assert graphed_callables.__all__ == [
        "__version__",
        "is_graph_capturing",
        "make_graphed_callables",
        "set_capture_end",
        "set_capture_start",
    ]
    assert not hasattr(graphed_callables, "_make_graphed_callables")
