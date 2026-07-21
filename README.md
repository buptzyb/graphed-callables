# graphed-callables

An extended, TE-compatible superset of `torch.cuda.make_graphed_callables`.

This is a standalone repository maintained as two stacked release branches:

- **`torch2.11/core`** is the pure-PyTorch base and never imports
  TransformerEngine.
- **`torch2.11/core+te2.16`** builds on `torch2.11/core` with optional
  TE-parity integrations.

**Status:** v0.1.0 release: complete B0-B4 TE stack on the complete C0-C14 core,
with byte-pinned PyTorch v2.11 and TransformerEngine v2.16 references. R0 adds
release metadata and automation without changing runtime behavior.
See `PROVENANCE.md` for the upstream baselines and commit map.

## Implemented in `core`

- Standalone `make_graphed_callables` on public `torch.cuda` APIs.
- Capture-state flags: `set_capture_start`, `set_capture_end`, and `is_graph_capturing`.
- Differential parity matrix against `torch.cuda.make_graphed_callables`.
- Cyclic GC is disabled around capture to prevent stream invalidation (TE #2092).
- Single ordered capture backbone with a synthetic one-chunk schedule; the
  internal legacy no-order capture implementation is removed, and callable /
  sample tuple counts are validated at the schedule boundary.
- All-eval tuples capture forward-only, mixed train/eval tuples fail fast, and
  `num_warmup_iters=0` is supported after caller-managed lazy initialization.
- `sample_kwargs` adds keyword-input pytrees; replay validates positional and
  sampled-keyword structure while ignoring top-level keyword ordering.
- Returned parameter gradients are cloned by default so later replays cannot
  overwrite retained `.grad` or hook tensors (TE PR #2937).
- `capture_time_hooks` provides four per-callable capture phases derived from
  TE PR #2831. Hooks receive only the original callable, run outside CUDA graph
  capture, must return `None`, and are never replayed. No-argument
  `pre_warmup_hook` and `post_warmup_hook` bracket the complete warmup phase once.
  Every warmup iteration follows the complete ordered forward/backward schedule.
- `retain_graph_in_backward=True` preserves the capture-time autograd graph for
  later capture-time consumers without changing first-order replay semantics.
- Capture-time gradients are harvested with `torch.autograd.backward` and
  `input.grad`, enabling reentrant and non-reentrant activation recomputation.
  Output pytrees may contain `None` leaves.
- `_order` and `_num_layers_per_chunk` expose the official TE v2.16
  chunk-major layout for multi-chunk, multi-microbatch schedules. Explicit
  schedules return one graphed function per invocation without replacing the
  original module forwards.
- `_reuse_graph_input_output_buffers=True` reuses schedule-compatible static
  inputs, deduplicates grad-output buffers, and weak-references graph-owned
  outputs and grad inputs after their capture lifetimes. The first complete
  warmup schedule removes unused parameters from the custom autograd input
  surface; later schedules must observe the same parameter set, so unused
  hooks are not spuriously called with `None`.
- Returned graphed callables accept reserved replay-time
  `cuda_graph_stream`/`cuda_graph_event` kwargs. A side stream first waits for
  the caller; afterwards the caller waits either a user-managed external graph
  event or, by default, the complete replay stream for both forward and backward.
- Every returned graphed callable has a per-invocation `reset()` method that
  releases its captured forward and backward graphs. Plain-callable and explicit
  ordered wrappers can then be captured again from their original callables.

## Implemented in `te`

- The optional `[te]` extra installs `transformer-engine[pytorch]>=2.16,<2.17`.
- TE is imported lazily only when a TE-specific feature asks for it. Missing,
  incompatible, or broken TE installations fail at that boundary with an
  actionable message; every core feature remains available without TE.
- Modules exposing the import-free `need_backward_dw()` / `backward_dw()`
  protocol receive a separately captured delayed weight-gradient graph. An
  explicit `_order` schedules each graph with a negative half-step after its
  matching backward and before that chunk's next backward; `_order=None` uses
  the same ordered backbone and captures wgrad immediately after dgrad. Fused
  containers are discovered via
  `_module_groups[*]._basic_ops`, replay retriggers Python accumulation/reduction
  hooks, buffer-reuse scheduling skips half-steps, and `reset()` releases the
  forward, backward, and wgrad graphs together. Delayed-wgrad modules require at
  least one warmup iteration so protocol discovery and eager wgrad flush can run.
  Every explicit warmup iteration executes `backward_dw()` only at its real
  fractional schedule step; the synthetic no-order path keeps the immediate
  post-backward compatibility behavior.
- Official TE v2.16 quantization controls are available through `enabled`,
  `calibrating`, `recipe`, `amax_reduction_group`, and
  `cache_quantized_params`. Per-callable enable flags, TE's default recipe,
  graph-aware autocast, backward amax updates, and first-microbatch cached-weight
  control match the released helper. The initial release deliberately omits
  TE's already-deprecated `fp8_*` aliases; post-v2.16 #3015 state
  getters/setters are intentionally excluded.
- Quantization support remains lazy: omitting every quantization argument does
  not by itself import TE. If the application already loaded compatible TE
  v2.16, B3 still uses its RNG tracker. With cached quantized parameters,
  replay must provide the reserved boolean `is_first_microbatch` keyword.
- When compatible TE v2.16 is already loaded by the application, its graph-safe
  RNG path snapshots and restores the default CUDA generator plus every active
  named `CudaRNGStatesTracker` generator. Named generators are registered with every
  forward, backward, and delayed-wgrad graph; runtimes without graph-safe
  tracker APIs fall back to preserving the ordinary torch CUDA RNG state. A
  core-only call does not import TE merely to discover tracker state.
- DelayedScaling capture saves and restores scale, amax-history, recipe, and
  reduction-group metadata for `TransformerEngineBaseModule` and fused
  `BasicOperation` instances. Replay refreshes the active recipe/group and
  global amax-buffer registration only for TE submodules that actually ran in
  that invocation's forward pass. A changed module-tree size is diagnosed
  explicitly instead of misapplying saved state.

## Source layout

- `graph.py` keeps the public overloads, public `make_graphed_callables`,
  TE-aligned `_make_graphed_callables`, and the complete ordered capture/replay
  spine.
- `_hooks.py` owns capture-time hook containers and validation.
- `_buffers.py` owns static-buffer weak-reference helpers.
- `_te.py` is the only lazy TransformerEngine import/version boundary.
- `_quantization.py` owns the clean TE v2.16 quantization option surface.
- `_te_state.py` owns optional TE RNG and module-state helpers without
  importing TE eagerly.

## Branches

- **`torch2.11/core`** — complete pure-PyTorch C0-C14 stack.
- **`torch2.11/core+te2.16`** — complete B0-B4 optional TransformerEngine
  stack plus the R0 v0.1.0 release layer.

## Install

PyTorch v2.11 is required. TransformerEngine remains optional:

```bash
pip install graphed-callables
pip install 'graphed-callables[te]'
```

For development from a source checkout:

```bash
pip install -e .
pip install -e '.[test,te]'
```

## Tests

```bash
python -m pytest -q
```

## Release verification

R0 artifacts are checked locally and in CI before publication:

```bash
python -m build
python scripts/check_release_artifacts.py dist
python -m twine check dist/*
```

Publishing a GitHub Release for a `v*` tag starts PyPI Trusted Publishing after
the `pypi` GitHub environment and pending publisher have been configured. Merely
pushing a tag does not publish a package. The workflow checks out the released
tag and verifies that it exactly matches the package version before requesting
an OIDC publishing token.
