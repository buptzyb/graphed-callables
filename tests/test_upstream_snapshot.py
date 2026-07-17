"""C1 byte and import-isolation guards for upstream reference snapshots."""

import hashlib
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "src" / "graphed_callables" / "_upstream"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pytorch_v2_13_snapshot_hash():
    assert _sha256(UPSTREAM / "torch_v2_13_0_cuda_graphs.py") == (
        "15b535903f0832cbfbf83070c663ed899a9fd87b5499befde5087b4c2962ed81"
    )


def test_transformer_engine_2_19_oracle_hash():
    assert _sha256(UPSTREAM / "transformer_engine_2_19_0_dev_graph.py") == (
        "8a487b64e2dd3ffb24e945e43ef68dc8f04cbfd5336bb65549104887a5dd57e4"
    )


def test_snapshots_are_not_imported_by_package():
    init_source = (ROOT / "src" / "graphed_callables" / "__init__.py").read_text(
        encoding="utf-8"
    )
    assert "_upstream" not in init_source


def test_third_party_licenses_are_present():
    license_dir = ROOT / "THIRD_PARTY_LICENSES"
    assert (license_dir / "LICENSE.pytorch").is_file()
    assert (license_dir / "LICENSE.transformerengine").is_file()
