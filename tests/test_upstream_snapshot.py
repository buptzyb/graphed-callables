"""C1 guards: reference-snapshot integrity, license preservation, never imported."""

import hashlib
import importlib
import pathlib
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "src/graphed_callables/_upstream"
PYTORCH_SNAPSHOT = UPSTREAM / "torch_v2_11_0_cuda_graphs.py"
TE_SNAPSHOT = UPSTREAM / "transformer_engine_v2_16_graph.py"
# torch/cuda/graphs.py at pytorch tag v2.11.0
# (commit 70d99e998b4955e0049d13a98d77ae1b14db1f45); see PROVENANCE.md.
PYTORCH_SHA256 = "1f4cf2183a1ef1897787c0dc6d13d5afe3ab57de1dd76bb9345323fd64b742b0"
# transformer_engine/pytorch/graph.py at TransformerEngine tag v2.16
# (commit 4220403e831d29e93868f7793693ea83f6b8b05b); see PROVENANCE.md.
TE_SHA256 = "e755f833083e06b8ff89553c952d38b1c7315205dc0ffffe4f142b7183e17fa7"


def test_snapshots_are_verbatim():
    assert hashlib.sha256(PYTORCH_SNAPSHOT.read_bytes()).hexdigest() == PYTORCH_SHA256
    assert hashlib.sha256(TE_SNAPSHOT.read_bytes()).hexdigest() == TE_SHA256


def test_upstream_licenses_preserved():
    licenses = ROOT / "THIRD_PARTY_LICENSES"
    pytorch = (licenses / "LICENSE.pytorch").read_text(encoding="utf-8")
    te = (licenses / "LICENSE.transformerengine").read_text(encoding="utf-8")
    assert "Redistribution" in pytorch
    assert "Apache License" in te

    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["license"] == "BSD-3-Clause AND Apache-2.0"


def test_snapshot_never_imported():
    importlib.import_module("graphed_callables")
    assert not any(m.startswith("graphed_callables._upstream") for m in sys.modules)
