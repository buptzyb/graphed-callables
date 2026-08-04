"""Graph-safe CUDA generator helpers.

The registration contract follows PyTorch's public ``CUDAGraph`` API and the
multi-generator handling in the pinned TransformerEngine oracle.  This module
depends only on torch; optional runtimes may contribute generators through the
same explicit interface without being imported here.

SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _deduplicate_generators(
    *generator_groups: Sequence[torch.Generator],
) -> tuple[torch.Generator, ...]:
    """Merge generator groups by object identity, preserving first use."""
    result: list[torch.Generator] = []
    seen: set[int] = set()
    for group in generator_groups:
        for generator in group:
            identity = id(generator)
            if identity not in seen:
                seen.add(identity)
                result.append(generator)
    return tuple(result)


def _canonicalize_extra_generators(
    extra_generators: Sequence[torch.Generator] | None,
) -> tuple[torch.Generator, ...]:
    """Validate the public extra-generator container without touching CUDA."""
    if extra_generators is None:
        return ()
    if isinstance(extra_generators, (str, bytes)) or not isinstance(extra_generators, Sequence):
        raise TypeError("extra_generators must be a sequence of CUDA generators or None.")

    validated: list[torch.Generator] = []
    for index, generator in enumerate(extra_generators):
        if not isinstance(generator, torch.Generator):
            raise TypeError(
                "extra_generators entries must be torch.Generator objects; "
                f"entry {index} has type {type(generator).__name__}."
            )
        if generator.device.type != "cuda":
            raise ValueError(
                "extra_generators entries must be CUDA generators; "
                f"entry {index} is on {generator.device}."
            )
        validated.append(generator)
    return _deduplicate_generators(validated)


def _register_extra_generators(
    generators: Sequence[torch.Generator],
    *graph_groups: Sequence[torch.cuda.CUDAGraph],
) -> None:
    """Register the same extra generators with every supplied graph group."""
    if not graph_groups:
        raise AssertionError("At least one CUDA graph group is required.")
    expected_length = len(graph_groups[0])
    if any(len(group) != expected_length for group in graph_groups[1:]):
        raise AssertionError("CUDA graph groups must have matching lengths.")
    for generator in generators:
        for graph_group in graph_groups:
            for graph in graph_group:
                graph.register_generator_state(generator)


class _GeneratorStateGuard:
    """Save and restore the default and explicit CUDA generator states."""

    def __init__(self, extra_generators: tuple[torch.Generator, ...]) -> None:
        self._requested = extra_generators
        self._generators: tuple[torch.Generator, ...] = ()
        self._states: tuple[torch.Tensor, ...] = ()
        self._started = False

    def start(self) -> tuple[torch.Generator, ...]:
        """Snapshot states and return non-default generators to register."""
        if self._started:
            raise RuntimeError("CUDA generator state guard was started more than once.")

        device_index = torch.cuda.current_device()
        default_generator = torch.cuda.default_generators[device_index]
        generators = _deduplicate_generators(
            (default_generator,),
            self._requested,
        )
        for generator in generators:
            generator_device = generator.device
            generator_index = (
                device_index if generator_device.index is None else generator_device.index
            )
            if generator_device.type != "cuda" or generator_index != device_index:
                raise ValueError(
                    "extra_generators must be on the current CUDA capture device "
                    f"cuda:{device_index}, but found {generator_device}."
                )

        states = tuple(generator.get_state().clone() for generator in generators)
        self._generators = generators
        self._states = states
        self._started = True
        return tuple(generator for generator in generators if generator is not default_generator)

    def restore(self) -> None:
        """Restore a started guard once; an unstarted guard is a no-op."""
        if not self._started:
            return
        try:
            for generator, state in zip(self._generators, self._states):
                generator.set_state(state)
        finally:
            self._generators = ()
            self._states = ()
            self._started = False


__all__ = [
    "_GeneratorStateGuard",
    "_canonicalize_extra_generators",
    "_deduplicate_generators",
    "_register_extra_generators",
]
