"""Shared test fixtures.

Native and standalone graphed callables leave reference cycles holding CUDA graphs. Reclaiming one
during a later capture invalidates that capture (TE #2092). The parity matrix
exercises the two unguarded PyTorch 2.13 baseline paths at C2, so drain garbage deterministically
around every test.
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
