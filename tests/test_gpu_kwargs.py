"""C6 GPU-tier tests for sample_kwargs and input pytree structure."""

import copy

import pytest
import torch

from graphed_callables import make_graphed_callables

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class ScaledLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)

    def forward(self, value, scale):
        return self.linear(value) * scale


def _graphed_and_reference():
    torch.manual_seed(1234)
    module = ScaledLinear().cuda()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module, (sample,), sample_kwargs={"scale": scale}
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
    assert torch.equal(output, reference_output)

    output.backward(torch.ones_like(output))
    reference_output.backward(torch.ones_like(reference_output))
    assert torch.equal(value.grad, reference_value.grad)
    assert torch.equal(scale.grad, reference_scale.grad)
    for parameter, reference_parameter in zip(
        module.parameters(), reference.parameters()
    ):
        assert torch.equal(parameter.grad, reference_parameter.grad)


@cuda_only
def test_nested_kwarg_pytree_matches_eager():
    class Nested(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value, payload):
            return self.linear(value) * payload["scale"] + payload["bias"]

    torch.manual_seed(1234)
    module = Nested().cuda()
    reference = copy.deepcopy(module)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    sample_payload = {
        "scale": torch.randn(4, 16, device="cuda", requires_grad=True),
        "bias": torch.randn(4, 16, device="cuda", requires_grad=True),
    }
    graphed = make_graphed_callables(
        module, (sample,), sample_kwargs={"payload": sample_payload}
    )

    torch.manual_seed(7)
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    payload = {
        "scale": torch.randn(4, 16, device="cuda", requires_grad=True),
        "bias": torch.randn(4, 16, device="cuda", requires_grad=True),
    }
    reference_value = value.detach().clone().requires_grad_(True)
    reference_payload = {
        key: tensor.detach().clone().requires_grad_(True)
        for key, tensor in payload.items()
    }
    output = graphed(value, payload=payload)
    reference_output = reference(reference_value, payload=reference_payload)
    output.backward(torch.ones_like(output))
    reference_output.backward(torch.ones_like(reference_output))
    assert torch.equal(output, reference_output)
    assert torch.equal(value.grad, reference_value.grad)
    for key in payload:
        assert torch.equal(payload[key].grad, reference_payload[key].grad)
    for parameter, reference_parameter in zip(
        module.parameters(), reference.parameters()
    ):
        assert torch.equal(parameter.grad, reference_parameter.grad)


@cuda_only
def test_missing_kwarg_raises():
    graphed, _, _ = _graphed_and_reference()
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(TypeError, match="'scale'.*not provided at replay"):
        graphed(value)


@cuda_only
def test_unexpected_kwargs_rejected_without_samples():
    module = torch.nn.Linear(16, 16).cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(module, (sample,))
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        graphed(sample, typo=sample)


@cuda_only
def test_extra_kwargs_are_ignored():
    graphed, _, reference = _graphed_and_reference()
    torch.manual_seed(7)
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value, scale=scale, unrelated=object())
    reference_output = reference(
        value.detach().clone().requires_grad_(True),
        scale=scale.detach().clone(),
    )
    assert torch.equal(output, reference_output)


@cuda_only
def test_top_level_kwarg_order_is_irrelevant():
    class TwoKeywords(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        def forward(self, value, scale, bias):
            return self.linear(value) * scale + bias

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
    assert torch.equal(output, module.linear(value) * scale + bias)


@cuda_only
def test_keyword_structure_drift_is_rejected():
    class SequenceKeyword(torch.nn.Module):
        def forward(self, value, payload):
            return value * payload[0] + payload[1]

    module = SequenceKeyword().cuda()
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    scale = torch.randn(4, 16, device="cuda", requires_grad=True)
    bias = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        module, (sample,), sample_kwargs={"payload": (scale, bias)}
    )
    with pytest.raises(ValueError, match="keyword argument structure"):
        graphed(sample, payload=[scale, bias])


@cuda_only
def test_replay_non_tensor_leaf_is_rejected():
    graphed, _, _ = _graphed_and_reference()
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    with pytest.raises(TypeError, match="replay input leaf must be a Tensor"):
        graphed(value, scale="not a tensor")


@cuda_only
def test_positional_structure_drift_is_rejected():
    def multiply_pair(pair):
        return pair[0] * pair[1]

    first = torch.randn(4, 16, device="cuda", requires_grad=True)
    second = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(multiply_pair, ((first, second),))
    assert torch.equal(graphed((first, second)), first * second)
    with pytest.raises(ValueError, match="positional argument structure"):
        graphed([first, second])


@cuda_only
def test_plain_callable_with_kwargs():
    def matmul_relu(value, weight=None):
        return torch.relu(value @ weight)

    torch.manual_seed(1234)
    weight = torch.randn(16, 16, device="cuda", requires_grad=True)
    sample = torch.randn(4, 16, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(
        matmul_relu, (sample,), sample_kwargs={"weight": weight}
    )
    value = torch.randn(4, 16, device="cuda", requires_grad=True)
    output = graphed(value, weight=weight)
    output.backward(torch.ones_like(output))
    reference_value = value.detach().clone().requires_grad_(True)
    reference_weight = weight.detach().clone().requires_grad_(True)
    reference_output = torch.relu(reference_value @ reference_weight)
    reference_output.backward(torch.ones_like(reference_output))
    assert torch.equal(output, reference_output)
    assert torch.equal(value.grad, reference_value.grad)
    assert torch.equal(weight.grad, reference_weight.grad)
