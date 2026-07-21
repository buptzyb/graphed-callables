"""R0 release metadata and publication guards."""

import pathlib

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import graphed_callables


ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = "0.2.0"


def _project_metadata() -> dict[str, object]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_release_version_is_final_and_consistent():
    project = _project_metadata()
    assert project["version"] == VERSION
    assert graphed_callables.__version__ == VERSION
    assert ".dev" not in VERSION


def test_release_metadata_names_public_locations():
    project = _project_metadata()
    assert project["name"] == "graphed-callables"
    assert project["license"] == "BSD-3-Clause AND Apache-2.0"
    assert project["urls"] == {
        "Homepage": "https://github.com/buptzyb/graphed-callables",
        "Repository": "https://github.com/buptzyb/graphed-callables.git",
        "Issues": "https://github.com/buptzyb/graphed-callables/issues",
    }
    assert "PROVENANCE.md" in project["license-files"]


def test_readme_documents_release_installation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install graphed-callables" in readme
    assert "pip install 'graphed-callables[te]'" in readme
    assert "`torch2.13/core`" in readme
    assert "`torch2.13/core+te2.19`" in readme
    assert "0.2.0" in readme
    assert "complete C0-C16 core stack" in readme
    assert "complete B0-B4 optional TE stack" in readme


def test_publish_workflow_is_release_and_oidc_gated():
    workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )
    assert "types: [published]" in workflow
    assert "github.event.release.tag_name" in workflow
    assert (
        workflow.index("persist-credentials: false")
        < workflow.index("ref: ${{ github.event.release.tag_name }}")
        < workflow.index("actions/setup-python")
    )
    assert 'tags: ["v*"]' not in workflow
    assert "id-token: write" in workflow
    assert "environment:" in workflow and "name: pypi" in workflow
    assert "pypa/gh-action-pypi-publish@release/v1" in workflow
