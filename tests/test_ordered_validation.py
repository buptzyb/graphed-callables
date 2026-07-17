"""C5 CPU validation for the canonical ordered-only implementation."""

import inspect

import pytest
import torch

from graphed_callables import make_graphed_callables
from graphed_callables.graph import _make_graphed_callables


def test_sample_args_count_must_match_callables_before_cuda():
    modules = (torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    sample_args = ((torch.randn(2, 4, requires_grad=True),),)
    with pytest.raises(ValueError, match="1 sample_args for 2 callables"):
        make_graphed_callables(modules, sample_args)


def test_explicit_schedule_is_not_public_until_c12():
    assert "_order" not in inspect.signature(make_graphed_callables).parameters
    assert "_num_layers_per_chunk" not in inspect.signature(
        make_graphed_callables
    ).parameters


def test_internal_source_has_one_order_loop_per_phase_and_no_no_order_branch():
    source = inspect.getsource(_make_graphed_callables)
    assert source.count("for c_id in _order:") == 2
    assert "_order is None" not in source
    assert "for warmup_iter in range(num_warmup_iters):" in source
    assert source.index("for warmup_iter in range(num_warmup_iters):") < source.index(
        "for c_id in _order:"
    )
