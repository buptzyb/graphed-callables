#!/usr/bin/env python3
"""Validate the contents and metadata of R0 wheel and sdist artifacts."""

from __future__ import annotations

import argparse
import email
import pathlib
import tarfile
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _require_suffixes(names: set[str], suffixes: set[str]) -> None:
    missing = sorted(
        suffix for suffix in suffixes if not any(name.endswith(suffix) for name in names)
    )
    if missing:
        raise AssertionError(f"Artifact is missing required paths: {missing}")


def _check_wheel(path: pathlib.Path, version: str) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = email.message_from_bytes(archive.read(metadata_name))

    if metadata["Name"] != "graphed-callables":
        raise AssertionError(f"Unexpected wheel name: {metadata['Name']}")
    if metadata["Version"] != version:
        raise AssertionError(f"Unexpected wheel version: {metadata['Version']}")
    if metadata["License-Expression"] != "BSD-3-Clause AND Apache-2.0":
        raise AssertionError(f"Unexpected wheel license: {metadata['License-Expression']}")

    _require_suffixes(
        names,
        {
            "graphed_callables/__init__.py",
            "graphed_callables/graph.py",
            "graphed_callables/_buffers.py",
            "graphed_callables/_hooks.py",
            "graphed_callables/_quantization.py",
            "graphed_callables/_rng.py",
            "graphed_callables/_te.py",
            "graphed_callables/_te_state.py",
            "graphed_callables/_upstream/torch_v2_13_0_cuda_graphs.py",
            "graphed_callables/_upstream/transformer_engine_2_19_0_dev_graph.py",
            ".dist-info/licenses/LICENSE",
            ".dist-info/licenses/PROVENANCE.md",
            ".dist-info/licenses/THIRD_PARTY_LICENSES/LICENSE.pytorch",
            ".dist-info/licenses/THIRD_PARTY_LICENSES/LICENSE.transformerengine",
        },
    )
    if any("/tests/" in name for name in names):
        raise AssertionError("Wheel must not contain the test suite")


def _check_sdist(path: pathlib.Path, version: str) -> None:
    expected_root = f"graphed_callables-{version}/"
    with tarfile.open(path, "r:gz") as archive:
        names = set(archive.getnames())

    if not all(name == expected_root[:-1] or name.startswith(expected_root) for name in names):
        raise AssertionError(f"sdist has paths outside {expected_root}")
    _require_suffixes(
        names,
        {
            "/LICENSE",
            "/PROVENANCE.md",
            "/README.md",
            "/pyproject.toml",
            "/scripts/check_release_artifacts.py",
            "/src/graphed_callables/_rng.py",
            "/.github/workflows/ci.yml",
            "/.github/workflows/publish.yml",
            "/tests/test_release.py",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dist", type=pathlib.Path, nargs="?", default=ROOT / "dist")
    args = parser.parse_args()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    wheels = sorted(args.dist.glob("*.whl"))
    sdists = sorted(args.dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise AssertionError(
            f"Expected one wheel and one sdist, got {len(wheels)} and {len(sdists)}"
        )

    _check_wheel(wheels[0], version)
    _check_sdist(sdists[0], version)
    print(f"Validated graphed-callables {version} wheel and sdist")


if __name__ == "__main__":
    main()
