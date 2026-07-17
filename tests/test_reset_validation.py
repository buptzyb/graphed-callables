"""C16 CPU validation for returned reset methods and documentation."""

import inspect

import graphed_callables.graph as graph_module
from graphed_callables import make_graphed_callables


def test_reset_is_not_a_public_capture_parameter():
    assert "reset" not in inspect.signature(make_graphed_callables).parameters


def test_reset_has_a_separate_public_docstring_section():
    doc = inspect.getdoc(make_graphed_callables)
    assert doc is not None
    arguments = doc.index("Arguments:")
    replay = doc.index("Replay-time keyword arguments:")
    methods = doc.index("Returned callable methods:")
    first_note = doc.index(".. note::")
    assert arguments < replay < methods < first_note
    assert methods < doc.index("reset()")
    assert "reset" not in inspect.getdoc(graph_module._make_graphed_callables)


def test_internal_source_keeps_te_attribute_factory_symbol():
    source = inspect.getsource(graph_module._make_graphed_callables)
    assert "def make_graphed_attribute_functions(" in source
    assert "def make_reset(" not in source
