"""B2 CPU tests for the released TE v2.16 quantization API surface."""

import contextlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from graphed_callables import make_graphed_callables
from graphed_callables._quantization import _canonicalize_quantization_options


_OPTION_DEFAULTS = {
    "enabled": None,
    "calibrating": None,
    "recipe": None,
    "amax_reduction_group": None,
    "cache_quantized_params": None,
}


def _options(num_callables=1, **overrides):
    return _canonicalize_quantization_options(
        num_callables, **(_OPTION_DEFAULTS | overrides)
    )


def test_public_quantization_defaults_and_docstring():
    signature = inspect.signature(make_graphed_callables)
    for name in _OPTION_DEFAULTS:
        assert signature.parameters[name].default is None
    docstring = inspect.getdoc(make_graphed_callables)
    assert "enabled (bool or tuple of bool, optional)" in docstring
    assert "Replay-time keyword arguments:" in docstring
    assert "is_first_microbatch (bool)" in docstring

    options = _options()
    assert options.requested is False
    assert options.enabled == (False,)
    assert options.calibrating is False
    assert options.recipe is None
    assert options.amax_reduction_group is None
    assert options.cache_quantized_params is False


def test_per_callable_enabled_validation():
    assert _options(2, enabled=True).enabled == (True, True)
    assert _options(2, enabled=(True, False)).enabled == (True, False)
    with pytest.raises(ValueError, match="enabled length.*callables length"):
        _options(2, enabled=(True,))
    with pytest.raises(TypeError, match="bool or a tuple of bools"):
        _options(2, enabled=[True, False])


@pytest.mark.parametrize(
    "legacy_name",
    (
        "fp8_enabled",
        "fp8_calibrating",
        "fp8_recipe",
        "fp8_group",
        "fp8_weight_caching",
    ),
)
def test_deprecated_quantization_names_are_not_public(legacy_name):
    signature = inspect.signature(make_graphed_callables)
    assert legacy_name not in signature.parameters
    assert legacy_name not in inspect.getdoc(make_graphed_callables)
    module = torch.nn.Linear(4, 4)
    sample = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        make_graphed_callables(module, (sample,), **{legacy_name: True})


def test_quantization_option_requests_te_at_feature_boundary(monkeypatch):
    from graphed_callables import _te

    def unavailable(_feature):
        raise RuntimeError("sentinel TE boundary")

    monkeypatch.setattr(_te, "require_te_quantization", unavailable)
    module = torch.nn.Linear(4, 4)
    sample = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="sentinel TE boundary"):
        make_graphed_callables(module, (sample,), enabled=False)


def test_tuple_length_fails_before_te_import(monkeypatch):
    from graphed_callables import _te

    imports = []
    monkeypatch.setattr(
        _te,
        "require_te_quantization",
        lambda feature: imports.append(feature),
    )
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    samples = tuple((torch.randn(2, 4, requires_grad=True),) for _ in modules)
    with pytest.raises(ValueError, match="enabled length.*callables length"):
        make_graphed_callables(modules, samples, enabled=(True,))
    assert imports == []


def test_module_call_is_restored_when_a_later_callable_is_invalid(monkeypatch):
    from graphed_callables import _te

    @contextlib.contextmanager
    def autocast(**_kwargs):
        yield

    quantization = SimpleNamespace(autocast=autocast)
    monkeypatch.setattr(
        _te,
        "require_te_quantization",
        lambda _feature: quantization,
    )
    module = torch.nn.Linear(4, 4)
    original_call = type(module).__call__
    callables = (module, lambda value: value)
    samples = tuple((torch.randn(2, 4),) for _ in callables)

    with pytest.raises(TypeError, match="Graphing for.*function.*not supported"):
        make_graphed_callables(callables, samples, enabled=(False, False))

    assert type(module).__call__ is original_call
