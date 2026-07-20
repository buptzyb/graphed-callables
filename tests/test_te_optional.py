"""B0 tests for the lazy, version-gated optional TE boundary."""

import importlib
import os
import pathlib
import subprocess
import sys
from importlib import metadata
from types import ModuleType

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _reset_adapter(monkeypatch):
    adapter = importlib.import_module("graphed_callables._te")
    monkeypatch.setattr(adapter, "_TE_CHECKED", False)
    monkeypatch.setattr(adapter, "_TE_MODULE", None)
    monkeypatch.setattr(adapter, "_TE_VERSION", None)
    monkeypatch.setattr(adapter, "_TE_ERROR", None)
    return adapter


def test_te_extra_is_optional_and_version_bounded():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["dependencies"] == ["torch>=2.13,<2.14"]
    assert project["project"]["optional-dependencies"]["te"] == [
        "transformer-engine[pytorch]>=2.19,<2.20"
    ]
    pythonpath = os.pathsep.join(
        path for path in (str(SRC), os.environ.get("PYTHONPATH")) if path
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import graphed_callables; "
            "assert not any(name.startswith('transformer_engine') "
            "for name in sys.modules)",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_top_level_import_does_not_load_adapter_or_te():
    pythonpath = os.pathsep.join(
        path for path in (str(SRC), os.environ.get("PYTHONPATH")) if path
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import graphed_callables; "
            "assert 'graphed_callables._te' not in sys.modules; "
            "assert not any(name.startswith('transformer_engine') for name in sys.modules)",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_core_feature_call_does_not_load_adapter_or_te():
    pythonpath = os.pathsep.join(
        path for path in (str(SRC), os.environ.get("PYTHONPATH")) if path
    )
    code = (
        "import sys\n"
        "import graphed_callables.graph as graph\n"
        "sentinel = object()\n"
        "graph._make_graphed_callables = lambda *args, **kwargs: sentinel\n"
        "assert graph.make_graphed_callables(lambda: None, ()) is sentinel\n"
        "assert 'graphed_callables._te' not in sys.modules\n"
        "assert not any(name.startswith('transformer_engine') "
        "for name in sys.modules)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_absent_te_reports_install_action_and_caches_failure(monkeypatch):
    adapter = _reset_adapter(monkeypatch)
    queries = []

    def absent(distribution):
        queries.append(distribution)
        raise metadata.PackageNotFoundError("transformer-engine")

    monkeypatch.setattr(adapter.metadata, "version", absent)
    assert adapter.te_available() is False
    with pytest.raises(RuntimeError, match="FP8 graph capture requires.*2.19") as caught:
        adapter.require_te("FP8 graph capture")
    assert "graphed-callables[te]" in str(caught.value)
    assert isinstance(caught.value.__cause__, metadata.PackageNotFoundError)
    assert queries == ["transformer-engine"]


@pytest.mark.parametrize("version", ("2.18.9", "2.20.0"))
def test_incompatible_te_fails_before_framework_import(monkeypatch, version):
    adapter = _reset_adapter(monkeypatch)
    imports = []
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: version)
    monkeypatch.setattr(
        adapter.importlib,
        "import_module",
        lambda name: imports.append(name),
    )

    assert adapter.te_available() is False
    error = adapter.te_required_error("TE module state capture")
    assert f"Installed version: {version}" in str(error)
    assert "requires TransformerEngine 2.19.x" in str(error)
    assert imports == []


@pytest.mark.parametrize(
    "version",
    ("2.19", "2.19.0", "2.19.0.dev0", "2.19.1+cuda13"),
)
def test_compatible_te_loads_lazily_and_is_cached(monkeypatch, version):
    adapter = _reset_adapter(monkeypatch)
    module = ModuleType("transformer_engine.pytorch")
    imports = []
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: version)

    def load(name):
        imports.append(name)
        return module

    monkeypatch.setattr(adapter.importlib, "import_module", load)
    assert adapter.require_te("TE RNG capture") is module
    assert adapter.te_available() is True
    assert adapter.require_te("TE RNG capture") is module
    assert imports == ["transformer_engine.pytorch"]


def test_loaded_compatible_te_detection_does_not_import_te(monkeypatch):
    adapter = _reset_adapter(monkeypatch)
    monkeypatch.delitem(sys.modules, "transformer_engine.pytorch", raising=False)
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: "2.19.0")
    assert adapter.compatible_te_is_loaded() is False

    module = ModuleType("transformer_engine.pytorch")
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", module)
    assert adapter.compatible_te_is_loaded() is True
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: "2.20.0")
    assert adapter.compatible_te_is_loaded() is False
    assert adapter._TE_CHECKED is False


def test_compatible_version_with_broken_extension_fails_fast(monkeypatch):
    adapter = _reset_adapter(monkeypatch)
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: "2.19.0")

    def broken(_name):
        raise OSError("missing TE shared library")

    monkeypatch.setattr(adapter.importlib, "import_module", broken)
    with pytest.raises(RuntimeError, match="TE backward_dw requires.*2.19") as caught:
        adapter.require_te("TE backward_dw")
    assert "missing TE shared library" in str(caught.value)
    assert isinstance(caught.value.__cause__, OSError)


def test_compatible_te_with_broken_quantization_runtime_fails_fast(monkeypatch):
    adapter = _reset_adapter(monkeypatch)
    module = ModuleType("transformer_engine.pytorch")
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: "2.19.0")

    def load(name):
        if name == "transformer_engine.pytorch":
            return module
        raise OSError("missing quantization extension")

    monkeypatch.setattr(adapter.importlib, "import_module", load)
    with pytest.raises(
        RuntimeError, match="FP8 graph capture requires.*quantization"
    ) as caught:
        adapter.require_te_quantization("FP8 graph capture")
    assert "missing quantization extension" in str(caught.value)
    assert isinstance(caught.value.__cause__, OSError)


def test_compatible_te_with_broken_rng_runtime_fails_fast(monkeypatch):
    adapter = _reset_adapter(monkeypatch)
    module = ModuleType("transformer_engine.pytorch")
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: "2.19.0")

    def load(name):
        if name == "transformer_engine.pytorch":
            return module
        raise OSError("missing RNG tracker extension")

    monkeypatch.setattr(adapter.importlib, "import_module", load)
    with pytest.raises(RuntimeError, match="TE graph capture requires.*RNG") as caught:
        adapter.require_te_rng("TE graph capture")
    assert "missing RNG tracker extension" in str(caught.value)
    assert isinstance(caught.value.__cause__, OSError)


def test_compatible_te_with_broken_graph_runtime_fails_fast(monkeypatch):
    adapter = _reset_adapter(monkeypatch)
    module = ModuleType("transformer_engine.pytorch")
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: "2.19.0")

    def load(name):
        if name == "transformer_engine.pytorch":
            return module
        raise OSError("missing CUDA graph extension")

    monkeypatch.setattr(adapter.importlib, "import_module", load)
    with pytest.raises(
        RuntimeError, match="TE module state requires.*CUDA graph"
    ) as caught:
        adapter.require_te_graph("TE module state")
    assert "missing CUDA graph extension" in str(caught.value)
    assert isinstance(caught.value.__cause__, OSError)


@pytest.mark.parametrize("version", ("unknown", "2", "v2.19"))
def test_unparseable_te_version_is_incompatible(monkeypatch, version):
    adapter = _reset_adapter(monkeypatch)
    monkeypatch.setattr(adapter.metadata, "version", lambda _distribution: version)
    assert adapter.te_available() is False
    assert "Cannot parse installed TransformerEngine version" in str(
        adapter.te_required_error("TE feature")
    )
