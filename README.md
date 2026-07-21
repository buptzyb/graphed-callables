# graphed-callables

An extended, TransformerEngine-compatible superset of
`torch.cuda.make_graphed_callables`.

This repository maintains baseline-specific stacked branches:

- `torch2.13/core` is the pure-PyTorch implementation and never imports
  TransformerEngine.
- `torch2.13/core+te2.19` adds optional TransformerEngine integration on top of
  the exact `core` tip.

**Status:** the v0.2.0 release tree contains the complete C0-C16 core stack,
the complete B0-B4 optional TE stack, and the R0 packaging layer. Its byte-pinned
oracles are PyTorch v2.13.0 and TransformerEngine commit `869f99c`, whose
version file was `2.19.0.dev0` at the pin. R0 changes package metadata and
release automation without changing graph runtime behavior. This repository
history does not itself create a tag, GitHub Release, or PyPI publication.

## Implemented through B4

- Complete reference-only snapshots of PyTorch v2.13.0 and the
  TransformerEngine 2.19 graph oracle at PR #3427 head `a3f1d527`, based on
  the unchanged `869f99c` graph blob.
- A standalone extraction of PyTorch v2.13.0
  `torch.cuda.make_graphed_callables` using only public PyTorch CUDA symbols.
- A TE-shaped internal `_make_graphed_callables` plus public
  `make_graphed_callables` wrapper. The full API docstring belongs directly to
  the public function, while the internal helper has only a short description.
- Public `set_capture_start`, `set_capture_end`, and `is_graph_capturing`
  helpers report whether the public wrapper is executing capture setup.
- Automatic cyclic GC is disabled only while CUDA graph contexts are active;
  both GC and capture-state flags are restored on every exceptional exit.
- All calls enter one canonical ordered backbone. A torch-style call is
  synthesized as one chunk and one microbatch with all forwards followed by
  reverse-order backwards.
- Every warmup iteration traverses that complete schedule, and graph capture
  repeats the same step order. Training outputs remain live only until their
  matching backward.
- Graph construction preserves and restores the current CUDA default generator
  even when capture fails. Users pass custom CUDA generators explicitly with
  the keyword-only `extra_generators` option; identity-deduplicated generators
  are registered with every forward, backward, and delayed-weight-gradient
  graph. The generator set is fixed by capture and must be supplied again when
  recapturing.
- Optional zero-argument `pre_warmup_hook` and `post_warmup_hook` callbacks run
  once around the complete warmup phase.
- Per-callable `forward_pre_hooks`, `forward_hooks`, `backward_pre_hooks`, and
  `backward_hooks` run around every warmup and capture schedule step. They
  receive the original callable, must return `None`, execute outside CUDA graph
  contexts, and are never invoked by replay.
- Module tuples must be uniformly training or uniformly evaluation mode.
  All-eval tuples capture forward graphs only and release each warmup output
  immediately; plain Python callables retain the PyTorch behavior and count as
  training callables.
- `num_warmup_iters=0` is supported when callers have already completed any
  required lazy initialization outside this helper.
- `sample_kwargs` adds Tensor-only keyword-input pytrees. Replay validates the
  positional and sampled-keyword structures, preserves capture-time top-level
  key order, and accepts reordered keyword syntax.
- `retain_graph_in_backward=True` preserves the capture-time autograd graph for
  later capture-time consumers without changing first-order replay semantics or
  enabling higher-order replay differentiation.
- Capture-time gradients are harvested with `torch.autograd.backward` and
  `input.grad`, enabling reentrant and non-reentrant activation recomputation.
  Output pytrees may contain `None` leaves; unused module parameters are filtered
  after the first warmup and the gradient-bearing set must remain stable.
- Real `_order` schedules expose TE-style multi-chunk and multi-microbatch
  capture. Invocation samples and returned wrappers use chunk-major, then
  microbatch, then layer layout; warmup and capture advance identical per-chunk
  indices. Explicit schedules leave the original module `forward` methods
  unchanged.
- Returned parameter gradients are cloned by default so later replays cannot
  overwrite retained `.grad` or hook tensors. The public opt-out deliberately
  exposes static-buffer aliasing (TE PR #2937).
- `_reuse_graph_input_output_buffers=True` reuses schedule-compatible static
  inputs, deduplicates grad-output buffers, and weak-references graph-owned
  outputs and gradients after their capture lifetimes. It requires an explicit
  training schedule, and returned outputs must be consumed before their
  scheduled buffers are reused. Capture-local strong references are dropped
  after their last consumer so they cannot pin otherwise reusable graph-pool
  storage.
- Returned graphed callables accept reserved replay-time
  `cuda_graph_stream`/`cuda_graph_event` kwargs. A side stream waits for its
  caller before forward and backward replay; afterwards the caller waits either
  for a user-managed external graph event or, by default, the complete replay
  stream.
- Every returned wrapper has an idempotent, terminal per-invocation `reset()`
  method that releases its forward, backward, and, when present,
  delayed-weight-gradient CUDA graphs together with captured static tensor,
  parameter, delayed-weight module, and TE/FP8 participating-module references.
  Forward replay, backward replay, eager module fallback, and `backward_dw()`
  all raise the same
  `RuntimeError` after reset. Plain callables and explicit ordered
  wrappers can then be captured again from their original callable.
- Differential CUDA output/gradient/error tests against the native helper. C2
  retains the inherited cyclic-GC capture hazard as explicit baseline evidence.

The runtime helper boundary now also includes `_buffers.py` for TE-derived
weak-reference views and project-owned pytree-compatible buffer signatures.
`graph.py` retains the ordered reuse/lifetime loop so its control flow remains
directly comparable with the pinned TE oracle. `_quantization.py` owns pure
normalization of the five current quantization options. `_te_state.py` owns
TE tracker generator discovery plus TE/FP8 module-state save, restore, and
replay preparation; generic generator validation, state lifetime, and graph
registration remain in the pure-torch `_rng.py`. `_te.py` is the lazy import
and version boundary.

The optional `[te]` extra installs `transformer-engine[pytorch]>=2.19,<2.20`.
TransformerEngine is imported lazily only when a TE-specific feature requests
it. Missing, incompatible, or broken installations fail at that boundary with
an actionable message; all core functionality remains usable without TE. The
project-owned `_te.py` module is the only TE import and version boundary.

Delayed weight-gradient capture is import-free and discovered by protocol:
direct modules expose `need_backward_dw`/`backward_dw`, while fused containers
expose their basic operations. Explicit schedules execute delayed weight
gradients only at the matching negative half-step (for example, `-2.5` after
`-2`); the synthetic `_order=None` schedule preserves the torch-style behavior
by running the half-step immediately after backward. Returned wrappers expose
`backward_dw()` for replay, including accumulation/reduction hooks, and
`reset()` releases forward, backward, and delayed-weight-gradient graphs and
their retained state together. Buffer reuse follows the same strict half-step
ordering and lifetime rules. Explicit graph-safe generators are registered
with forward, backward, and delayed-weight-gradient graph groups.

TE 2.19 quantization capture is available through `enabled`, `calibrating`,
`recipe`, `amax_reduction_group`, and `cache_quantized_params`. Per-callable
enable flags select graph-aware TE autocast; enabling quantization without an
explicit recipe uses TE's default recipe. The helper restores its temporary
class-level call wrappers on every success or failure and leaves the base path
free of TE imports when all five options are omitted.

Cached quantized parameters use TE PR #3015's public state-manager API. Replay
then requires the reserved boolean `is_first_microbatch`: the first microbatch
updates the cached quantized weights and later microbatches reuse them. The
same first-module boundary performs TE's backward amax reduction/update. This
standalone package exposes only the five current option names and carries no
deprecated compatibility spellings from TE's older public API.

When compatible TE 2.19 is already loaded by the application, or quantization
activates the optional TE path, B3 reads generator-valued entries from TE's
`get_all_rng_states()` tracker publication and merges them by object identity
with the user's `extra_generators`. The C6 pure-torch guard then saves,
registers, and restores the merged set for forward, backward, and
delayed-weight-gradient graphs. Tensor-form legacy states are not registered.
Runtimes without graph-safe tracker support retain the core default-and-explicit
generator behavior, and ordinary base calls do not import TransformerEngine
merely to discover tracker state. B3 never scans arbitrary Python objects: a
custom generator outside the TE tracker must be passed in `extra_generators`.
Reset and recapture after changing either the explicit or tracker generator
set, because existing graphs retain the generators active at construction.

B4 saves and restores DelayedScaling tensor and metadata state for
`TransformerEngineBaseModule` and fused `BasicOperation` instances around
capture. Replay refreshes the active recipe, reduction group, and global amax
buffer only for TE submodules that actually participated in that invocation's
forward pass. A changed module tree is diagnosed explicitly instead of
misapplying saved state. Previously uninitialized quantized operations retain
the capture-created static FP8 objects required by their graphs, and `reset()`
releases the per-invocation participating-module set.

## Branches

- `torch2.13/core` is the complete C0-C16 pure-PyTorch stack.
- `torch2.13/core+te2.19` is the complete B0-B4 optional TransformerEngine
  stack plus the R0 v0.2.0 packaging layer.

## Install

PyTorch 2.13 is required. TransformerEngine remains optional:

```bash
pip install graphed-callables
pip install 'graphed-callables[te]'
```

## Development

PyTorch 2.13 and Python 3.10 or newer are required.

```bash
python -m pip install -e '.[test]'
python -m pip install -e '.[test,te]'
python -m pytest -q
```

## Release verification

R0 artifacts are checked locally and in CI before publication:

```bash
python -m build
python scripts/check_release_artifacts.py dist
python -m twine check dist/*
```

Publishing a GitHub Release for a `v*` tag starts PyPI Trusted Publishing only
after the `pypi` GitHub environment and pending publisher have been configured.
Merely pushing a branch or tag does not publish a package. The workflow checks
out the released tag and verifies that it exactly matches the package version
before requesting an OIDC publishing token.

See `PROVENANCE.md` for the commit-by-commit source map.
