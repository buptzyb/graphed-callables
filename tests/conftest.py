"""Shared test fixtures.

Graphed callables leave reference cycles (autograd Function closures holding
CUDA graphs). If the cycle collector reclaims them while a later capture is
active, the capture is invalidated (see TE #2092 / _graph_context_wrapper).
Our implementation guards its own captures, but the parity tests also run the
*native* torch implementation, which has no guard — so drain garbage
deterministically around every test.
"""

import gc

import pytest
import torch


@pytest.fixture(autouse=True)
def _drain_garbage_between_tests():
    gc.collect()
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
