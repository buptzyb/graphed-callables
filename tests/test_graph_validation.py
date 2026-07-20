"""C2 CPU-tier tests: validation/error paths that trigger before CUDA use, flags API."""

import pytest
import torch

import graphed_callables
from graphed_callables import (
    is_graph_capturing,
    make_graphed_callables,
    set_capture_end,
    set_capture_start,
)
from graphed_callables._buffers import (
    _torch_dtype_to_np_typestr,
    make_weak_ref,
)
from graphed_callables.graph import _none_grad_context_wrapper


def test_none_grad_context_restores_duplicate_input_after_exception():
    value = torch.randn(2, 4, requires_grad=True)
    original_grad = torch.full_like(value, 3.0)
    value.grad = original_grad

    with pytest.raises(RuntimeError, match="capture failed"):
        with _none_grad_context_wrapper((value, value)):
            assert value.grad is None
            value.grad = torch.ones_like(value)
            raise RuntimeError("capture failed")

    assert value.grad is original_grad


def test_public_docstring_lives_on_public_function():
    import inspect

    from graphed_callables.graph import _make_graphed_callables

    public_doc = inspect.getdoc(make_graphed_callables)
    internal_doc = inspect.getdoc(_make_graphed_callables)
    assert public_doc is not None and "Arguments:" in public_doc
    assert internal_doc == "Helper method for `make_graphed_callables`."
    assert make_graphed_callables.__doc__ != _make_graphed_callables.__doc__


def test_capture_flags_toggle():
    set_capture_end()  # make order-independent of any earlier failed capture
    assert is_graph_capturing() is False
    set_capture_start()
    assert is_graph_capturing() is True
    set_capture_end()
    assert is_graph_capturing() is False


def test_base_signature_matches_torch_native():
    """The first five parameters (name, default, order) must match torch native."""
    import inspect

    ours = inspect.signature(make_graphed_callables)
    native = inspect.signature(torch.cuda.make_graphed_callables)
    native_params = list(native.parameters.values())
    ours_params = list(ours.parameters.values())[: len(native_params)]
    assert [(p.name, p.default) for p in ours_params] == [
        (p.name, p.default) for p in native_params
    ]
    additive_parameters = list(ours.parameters.values())[len(native_params) :]
    assert [
        (parameter.name, parameter.default) for parameter in additive_parameters
    ] == [
        ("sample_kwargs", None),
        ("clone_param_grads_on_return", True),
        ("retain_graph_in_backward", False),
        ("pre_warmup_hook", None),
        ("post_warmup_hook", None),
        ("capture_time_hooks", None),
        ("enabled", None),
        ("calibrating", None),
        ("recipe", None),
        ("amax_reduction_group", None),
        ("cache_quantized_params", None),
        ("_order", None),
        ("_num_layers_per_chunk", None),
        ("_reuse_graph_input_output_buffers", False),
    ]
    clone_parameter = ours.parameters["clone_param_grads_on_return"]
    assert clone_parameter.name == "clone_param_grads_on_return"
    assert clone_parameter.default is True
    assert f"_{clone_parameter.name}" not in ours.parameters


def test_preregistered_module_hooks_rejected():
    lin = torch.nn.Linear(4, 4)
    lin.register_forward_hook(lambda m, i, o: None)
    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="must not have hooks"):
        make_graphed_callables(lin, (x,))


def test_preregistered_module_backward_pre_hooks_rejected():
    lin = torch.nn.Linear(4, 4)
    lin.register_full_backward_pre_hook(lambda module, grad_output: None)
    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="must not have hooks"):
        make_graphed_callables(lin, (x,))


@pytest.mark.parametrize(
    ("capture_time_hooks", "error", "message"),
    [
        ((), TypeError, "must be a list"),
        ([], ValueError, "0 entries but there are 1 callables"),
        ([42], TypeError, "entries must be dicts or None"),
        ([{"forward_hooks_with_kwargs": {}}], ValueError, "Unknown.*keys"),
        ([{"forward_hooks": []}], TypeError, "must be a dict"),
        ([{"forward_hooks": {"bad": 42}}], TypeError, "must be callable"),
    ],
)
def test_capture_time_hook_containers_are_validated(
    capture_time_hooks, error, message
):
    linear = torch.nn.Linear(4, 4)
    args = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(error, match=message):
        make_graphed_callables(
            linear, args, capture_time_hooks=capture_time_hooks
        )


def test_trainable_buffer_rejected():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("b", torch.zeros(4).requires_grad_(True))

        def forward(self, x):
            return x + self.b

    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(AssertionError, match="only parameters may be trainable"):
        make_graphed_callables(M(), (x,))


def test_mixed_training_inference_rejected():
    training = torch.nn.Linear(4, 4)
    inference = torch.nn.Linear(4, 4).eval()
    args = (
        (torch.randn(2, 4, requires_grad=True),),
        (torch.randn(2, 4, requires_grad=True),),
    )
    with pytest.raises(RuntimeError, match="all in training or all in inference"):
        make_graphed_callables((training, inference), args)


def test_sample_args_count_must_match_callables():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    args = ((torch.randn(2, 4, requires_grad=True),),)
    with pytest.raises(ValueError, match="1 sample_args for 2 callables"):
        make_graphed_callables(modules, args)


def test_sample_kwargs_count_must_match_callables():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    args = ((torch.randn(2, 4, requires_grad=True),),) * 2
    with pytest.raises(ValueError, match="1 sample_kwargs for 2 callables"):
        make_graphed_callables(
            modules, args, sample_kwargs=({"scale": torch.ones(1)},)
        )


def test_sample_kwargs_container_type_is_validated():
    linear = torch.nn.Linear(4, 4)
    args = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(TypeError, match="single callable.*dict"):
        make_graphed_callables(linear, args, sample_kwargs=())
    with pytest.raises(TypeError, match="tuple of dicts"):
        make_graphed_callables((linear,), (args,), sample_kwargs={})


def test_sample_kwargs_keys_must_be_strings():
    linear = torch.nn.Linear(4, 4)
    args = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(TypeError, match="keys must all be strings"):
        make_graphed_callables(linear, args, sample_kwargs={1: torch.ones(1)})


def test_non_tensor_sample_kwargs_rejected():
    linear = torch.nn.Linear(4, 4)
    with pytest.raises(AssertionError, match="only Tensors"):
        make_graphed_callables(
            linear,
            (torch.randn(2, 4, requires_grad=True),),
            sample_kwargs={"payload": {"bad_leaf": "not a tensor"}},
        )


def test_non_tensor_sample_args_rejected():
    lin = torch.nn.Linear(4, 4)
    with pytest.raises(AssertionError, match="only Tensors"):
        make_graphed_callables(lin, (torch.randn(2, 4), 7))


def test_non_leaf_requires_grad_sample_rejected_before_cuda_use():
    linear = torch.nn.Linear(4, 4)
    leaf = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="must be leaf tensors or have retain_grad"):
        make_graphed_callables(linear, (leaf * 2,))


def _ordered_validation_inputs(num_samples=4):
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    sample_args = tuple(
        (torch.randn(2, 4, requires_grad=True),) for _ in range(num_samples)
    )
    return modules, sample_args


@pytest.mark.parametrize(
    ("order", "error", "message"),
    [
        ((1, 2, -2, -1), TypeError, "must be a list"),
        ([], ValueError, "must not be empty"),
        ([1.5, 2, -2, -1], ValueError, "negative wgrad half-steps"),
        ([True, 2, -2, -1], ValueError, "finite, non-zero numbers"),
        ([float("inf"), 2, -2, -1], ValueError, "finite, non-zero numbers"),
        ([1, 2, -2.25, -1], ValueError, "negative wgrad half-steps"),
        ([1, 0, -1, 0], ValueError, "must be non-zero"),
        ([-1, -1], ValueError, "at least one forward"),
        ([1, -2], ValueError, "chunk ids must be within"),
        ([1, 2, -2, -1, 1], ValueError, "num_model_chunks"),
        ([2, 2, -2, -2], ValueError, "must appear exactly"),
    ],
)
def test_order_entries_are_validated_before_cuda(order, error, message):
    modules, sample_args = _ordered_validation_inputs()
    with pytest.raises(error, match=message):
        make_graphed_callables(modules, sample_args, _order=order)


def test_order_requires_tuple_callables():
    module = torch.nn.Linear(4, 4)
    sample = (torch.randn(2, 4, requires_grad=True),)
    with pytest.raises(ValueError, match="requires a tuple of callables"):
        make_graphed_callables(module, sample, _order=[1, -1])


def test_wgrad_half_step_schedule_boundaries_before_cuda():
    modules, sample_args = _ordered_validation_inputs()
    half_step_order = [1, 2, -2, -2.5, -1, -1.5]
    with pytest.raises(ValueError, match="must be provided.*half-steps"):
        make_graphed_callables(modules, sample_args, _order=half_step_order)
    with pytest.raises(ValueError, match="exactly one layer"):
        make_graphed_callables(
            modules,
            sample_args,
            _order=half_step_order,
            _num_layers_per_chunk=[2, 1],
        )
    with pytest.raises(RuntimeError, match="training mode.*backward_dw"):
        make_graphed_callables(
            tuple(module.eval() for module in modules),
            sample_args,
            _order=half_step_order,
            _num_layers_per_chunk=[1, 1],
        )


def test_order_sample_and_layer_dimensions_are_validated():
    modules, two_samples = _ordered_validation_inputs(num_samples=2)
    with pytest.raises(ValueError, match="Cannot derive layers per chunk"):
        make_graphed_callables(
            modules,
            two_samples,
            _order=[1, 2, 1, 2, -2, -1, -2, -1],
        )

    _, four_samples = _ordered_validation_inputs()
    with pytest.raises(ValueError, match="Callables should have 4 entries"):
        make_graphed_callables(
            modules,
            four_samples,
            _order=[1, 2, -2, -1],
            _num_layers_per_chunk=[2, 2],
        )
    with pytest.raises(ValueError, match="list of 2 integers"):
        make_graphed_callables(
            modules,
            four_samples,
            _order=[1, 2, -2, -1],
            _num_layers_per_chunk=[1, 1, 1],
        )
    with pytest.raises(ValueError, match="positive integers"):
        make_graphed_callables(
            modules,
            two_samples,
            _order=[1, 2, -2, -1],
            _num_layers_per_chunk=[1, 0],
        )


def test_order_sample_kwargs_are_per_invocation():
    modules, sample_args = _ordered_validation_inputs()
    with pytest.raises(ValueError, match="sample_kwargs and sample_args"):
        make_graphed_callables(
            modules,
            sample_args,
            sample_kwargs=({}, {}),
            _order=[1, 2, 1, 2, -2, -1, -2, -1],
        )


def test_buffer_reuse_requires_explicit_order():
    module = torch.nn.Linear(4, 4)
    sample = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(ValueError, match="_order.*must be provided"):
        make_graphed_callables(
            module,
            (sample,),
            _reuse_graph_input_output_buffers=True,
        )


def test_buffer_reuse_requires_training_mode():
    module = torch.nn.Linear(4, 4).eval()
    sample_args = ((torch.randn(2, 4),),)
    with pytest.raises(RuntimeError, match="only available in training"):
        make_graphed_callables(
            (module,),
            sample_args,
            _order=[1, -1],
            _reuse_graph_input_output_buffers=True,
        )


def test_weak_ref_helper_validation_without_cuda():
    cpu_tensor = torch.randn(2, 4)
    assert make_weak_ref(cpu_tensor) is cpu_tensor
    with pytest.raises(TypeError, match="Unsupported dtype"):
        _torch_dtype_to_np_typestr(torch.float64)
    with pytest.raises(TypeError, match="Invalid type object"):
        make_weak_ref(object())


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


def test_public_api_surface():
    assert set(graphed_callables.__all__) >= {
        "make_graphed_callables",
        "is_graph_capturing",
        "set_capture_start",
        "set_capture_end",
    }
