"""C0 packaging and optional-dependency boundaries."""

import os
import pathlib
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import graphed_callables


ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _project() -> dict[str, object]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_development_version_is_consistent():
    assert _project()["version"] == "0.2.0.dev0"
    assert graphed_callables.__version__ == "0.2.0.dev0"


def test_torch_baseline_dependency_is_exact_minor():
    assert _project()["dependencies"] == ["torch>=2.13,<2.14"]


def test_base_package_has_no_te_dependency():
    project = _project()
    deps = project["dependencies"]
    assert not any("transformer" in dep.lower() for dep in deps)
    assert "te" not in project.get("optional-dependencies", {})


def test_import_does_not_load_te():
    pythonpath = os.pathsep.join(
        path for path in (str(SRC), os.environ.get("PYTHONPATH")) if path
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import graphed_callables as mod; "
            "assert mod.__version__ == '0.2.0.dev0'; "
            "assert not any(name.startswith('transformer_engine') for name in sys.modules)",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
