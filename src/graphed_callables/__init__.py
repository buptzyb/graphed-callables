"""Enhanced, TE-compatible superset of ``torch.cuda.make_graphed_callables``.

Public API follows torch v2.11.0 semantics as the base contract, extended
additively. See PROVENANCE.md for the upstream baseline.
"""

from .graph import (
    is_graph_capturing,
    make_graphed_callables,
    set_capture_end,
    set_capture_start,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "__version__",
    "is_graph_capturing",
    "make_graphed_callables",
    "set_capture_end",
    "set_capture_start",
]
