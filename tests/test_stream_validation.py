"""C15 CPU validation for replay-time CUDA stream controls."""

import inspect

import pytest
import torch

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


@pytest.mark.parametrize("reserved_key", ("cuda_graph_stream", "cuda_graph_event"))
def test_sample_kwargs_reject_replay_control_names(reserved_key):
    module = torch.nn.Linear(4, 4)
    sample = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(ValueError, match="reserved replay-control keys"):
        make_graphed_callables(
            module,
            (sample,),
            sample_kwargs={reserved_key: sample},
        )


def test_replay_controls_are_not_public_capture_parameters():
    parameters = inspect.signature(make_graphed_callables).parameters
    assert "cuda_graph_stream" not in parameters
    assert "cuda_graph_event" not in parameters


def test_replay_controls_have_a_separate_public_docstring_section():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    arguments = doc.index("Arguments:")
    replay = doc.index("Replay-time keyword arguments:")
    first_note = doc.index(".. note::")
    assert arguments < replay < first_note
    assert replay < doc.index("cuda_graph_stream")
    assert replay < doc.index("cuda_graph_event")
    assert "cuda_graph_stream" not in inspect.getdoc(
        graph_module._make_graphed_callables
    )
