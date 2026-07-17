"""C0 scaffold guards: import without TE, TE-independence of source and metadata."""

import importlib
import pathlib
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def test_import_without_te():
    mod = importlib.import_module("graphed_callables")
    assert mod.__version__
    assert not any(m.startswith("transformer_engine") for m in sys.modules)


def test_no_te_tokens_in_core_source():
    hits = [
        str(p)
        for p in SRC.rglob("*.py")
        if "_upstream" not in p.parts
        if "transformer_engine" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"TE tokens found in core source: {hits}"


def test_no_te_in_dependencies():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert not any("transformer" in d.lower() for d in deps), deps
