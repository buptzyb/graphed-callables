"""C9 GPU tests for sample_kwargs and replay input pytree structure."""

import copy

import pytest
import torch

from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _ScaledLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)

    def forward(self, value, scale):
        return self.linear(value) * scale


def _graphed_and_reference():
    torch.manual_seed(1234)
    module = _ScaledLinear().cuda()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module,
        (sample,),
        sample_kwargs={"scale": scale},
    )
    return graphed, module, reference


@cuda_only
def test_kwarg_forward_backward_matches_eager():
    graphed, module, reference = _graphed_and_reference()
    torch.manual_seed(7)
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    reference_value = value.detach().clone().requires_grad_(True)
    reference_scale = scale.detach().clone().requires_grad_(True)

    output = graphed(value, scale=scale)
    reference_output = reference(reference_value, scale=reference_scale)
    output.backward(torch.ones_like(output))
    reference_output.backward(torch.ones_like(reference_output))

    assert torch.equal(output, reference_output)
    assert torch.equal(value.grad, reference_value.grad)
    assert torch.equal(scale.grad, reference_scale.grad)
    for parameter, reference_parameter in zip(module.parameters(), reference.parameters()):
        assert torch.equal(parameter.grad, reference_parameter.grad)


@cuda_only
def test_nested_positional_and_keyword_pytrees_match_eager():
    class Nested(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, values, payload):
            return self.linear(values["left"] + values["right"]) * payload[0] + payload[1]

    torch.manual_seed(1234)
    module = Nested().cuda()
    reference = copy.deepcopy(module)
    sample_values = {
        "left": torch.randn(4, 16, device="cuda", requires_grad=True),
        "right": torch.randn(4, 16, device="cuda", requires_grad=True),
    }
    sample_payload = (
        torch.randn(4, 16, device="cuda", requires_grad=True),
        torch.randn(4, 16, device="cuda", requires_grad=True),
    )
    graphed = make_graphed_callables(
        module,
        (sample_values,),
        sample_kwargs={"payload": sample_payload},
    )

    values = {
        "left": torch.randn(4, 16, device="cuda", requires_grad=True),
        "right": torch.randn(4, 16, device="cuda", requires_grad=True),
    }
    payload = (
        torch.randn(4, 16, device="cuda", requires_grad=True),
        torch.randn(4, 16, device="cuda", requires_grad=True),
    )
    reference_values = {
        key: value.detach().clone().requires_grad_(True) for key, value in values.items()
    }
    reference_payload = tuple(value.detach().clone().requires_grad_(True) for value in payload)

    output = graphed(values, payload=payload)
    reference_output = reference(reference_values, payload=reference_payload)
    output.sum().backward()
    reference_output.sum().backward()

    assert torch.equal(output, reference_output)
    for key in values:
        assert torch.equal(values[key].grad, reference_values[key].grad)
    for value, reference_value in zip(payload, reference_payload):
        assert torch.equal(value.grad, reference_value.grad)


@cuda_only
def test_tuple_callables_keep_per_callable_keyword_surfaces():
    modules = (_ScaledLinear().cuda(), _ScaledLinear().cuda())
    samples = tuple((torch.randn(4, 16, device="cuda", requires_grad=True),) for _ in modules)
    scales = tuple(torch.randn(4, 16, device="cuda", requires_grad=True) for _ in modules)
    graphed = make_graphed_callables(
        modules,
        samples,
        sample_kwargs=tuple({"scale": scale} for scale in scales),
    )
    values = tuple(torch.randn(4, 16, device="cuda", requires_grad=True) for _ in modules)
    outputs = tuple(
        function(value, scale=scale) for function, value, scale in zip(graphed, values, scales)
    )
    for output in reversed(outputs):
        output.sum().backward()
    assert all(value.grad is not None for value in values)
    assert all(scale.grad is not None for scale in scales)


@cuda_only
def test_missing_sampled_kwarg_is_rejected():
    graphed, _, _ = _graphed_and_reference()
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(TypeError, match="'scale'.*not provided at replay"):
        graphed(value)


@cuda_only
def test_unexpected_kwargs_are_rejected_without_samples():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        graphed(sample, typo=sample)


@cuda_only
def test_additional_kwargs_are_ignored_when_a_keyword_was_sampled():
    graphed, _, reference = _graphed_and_reference()
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value, scale=scale, future_control=object())
    reference_output = reference(
        value.detach().clone().requires_grad_(True),
        scale=scale.detach().clone(),
    )
    assert torch.equal(output, reference_output)


@cuda_only
def test_top_level_kwarg_order_is_irrelevant():
    class TwoKeywords(torch.nn.Module):
        def forward(self, value, scale, bias):
            return value * scale + bias

    module = TwoKeywords().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    bias = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module,
        (sample,),
        sample_kwargs={"scale": scale, "bias": bias},
    )
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value, bias=bias, scale=scale)
    assert torch.equal(output, value * scale + bias)


@cuda_only
def test_positional_and_keyword_structure_drift_are_rejected():
    def combine(pair, payload):
        return pair[0] * payload["scale"] + pair[1]

    first = torch.randn(4, 16, device="cuda", requires_grad=True)
    second = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        combine,
        ((first, second),),
        sample_kwargs={"payload": {"scale": scale}},
    )
    with pytest.raises(ValueError, match="positional argument structure"):
        graphed([first, second], payload={"scale": scale})
    with pytest.raises(ValueError, match="keyword argument structure"):
        graphed((first, second), payload=[scale])


@cuda_only
def test_replay_non_tensor_leaf_is_rejected():
    graphed, _, _ = _graphed_and_reference()
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(TypeError, match="replay input leaf must be a Tensor"):
        graphed(value, scale="not a tensor")


@cuda_only
def test_plain_callable_with_kwargs():
    def matmul_relu(value, weight=None):
        return torch.relu(value @ weight)

    torch.manual_seed(1234)
    weight = torch.randn(16, 16, device="cuda", requires_grad=True)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        matmul_relu,
        (sample,),
        sample_kwargs={"weight": weight},
    )
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value, weight=weight)
    output.backward(torch.ones_like(output))
    assert value.grad is not None
    assert weight.grad is not None


@cuda_only
def test_inference_capture_accepts_keyword_pytrees():
    module = _ScaledLinear().cuda().eval()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda")
    scale = torch.randn(4, 16, device="cuda")
    graphed = make_graphed_callables(
        module,
        (sample,),
        sample_kwargs={"scale": scale},
    )
    value = torch.randn(4, 16, device="cuda")
    replay_scale = torch.randn(4, 16, device="cuda")
    with torch.no_grad():
        output = graphed(value, scale=replay_scale)
        reference_output = reference(value, scale=replay_scale)
    assert torch.equal(output, reference_output)
