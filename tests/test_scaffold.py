"""C0/B0 guards for base-install independence from optional TE support."""

import os
import pathlib
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def test_import_without_te():
    # Run this boundary check in a fresh interpreter. TE integration tests may
    # legitimately have imported TransformerEngine earlier in this pytest
    # process, which must not weaken or invalidate the core-import assertion.
    pythonpath = os.pathsep.join(
        path for path in (str(SRC), os.environ.get("PYTHONPATH")) if path
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import graphed_callables as mod; "
            "assert mod.__version__; "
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


def test_no_te_tokens_in_core_source():
    hits = [
        str(p)
        for p in SRC.rglob("*.py")
        if "_upstream" not in p.parts
        if p.name != "_te.py"
        if "transformer_engine" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"TE tokens found in core source: {hits}"


def test_no_te_in_dependencies():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert not any("transformer" in d.lower() for d in deps), deps
