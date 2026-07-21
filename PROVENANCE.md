# Provenance

This history is an independent PyTorch 2.13 / TransformerEngine 2.19 feature
stack. It does not inherit implementation commits from earlier baseline
branches.

## Pinned upstream references

- PyTorch official tag `v2.13.0`, commit
  `cf30153c4c131c8164ee7798e5022d810682e2cb`.
  - Source: `torch/cuda/graphs.py`.
  - SHA256: `15b535903f0832cbfbf83070c663ed899a9fd87b5499befde5087b4c2962ed81`.
  - Snapshot: `src/graphed_callables/_upstream/torch_v2_13_0_cuda_graphs.py`.
- TransformerEngine 2.19 base oracle, commit
  `869f99c47d5773e3dbf4a85d4cc8679c4e050089` (`2.19.0.dev0` at the pin),
  plus PR #3427 fixed head
  `a3f1d527a9fd879ba7133505814a289b3b2da9c7`. PR base
  `e6690f47939395940f24cc1fe0c798f792330b7d` and `869f99c` share the exact
  `graph.py` Git blob `b298b3d8fff9c36f9fce7e520bbb8fb08078cfbd`.
  - Source: `transformer_engine/pytorch/graph.py`.
  - Patched snapshot SHA256:
    `8a487b64e2dd3ffb24e945e43ef68dc8f04cbfd5336bb65549104887a5dd57e4`.
  - Snapshot:
    `src/graphed_callables/_upstream/transformer_engine_2_19_0_dev_graph.py`.

Both snapshots are reference-only and never imported by runtime code.

## Commit map

| Commit | Adds | Source |
|--------|------|--------|
| C0 | Standalone package scaffold, base dependency boundary, and CI | Project-owned (BSD-3-Clause) |
| C1 | Complete upstream snapshots, hashes, and licenses | PyTorch v2.13.0 (BSD-3-Clause), TransformerEngine `869f99c`, and PR #3427 head `a3f1d527` (Apache-2.0) |
| C2 | Standalone `make_graphed_callables` baseline and parity matrix | PyTorch v2.13.0 `torch/cuda/graphs.py` (BSD-3-Clause); public-symbol adaptation only |
| C3 | TE-shaped `_make_graphed_callables`/public wrapper, capture-state API, overloads, and direct public docstring | TransformerEngine `869f99c` `graph.py` lines 32–72, 145–163, and 1336 onward (Apache-2.0), retaining the C2 PyTorch implementation body |
| C4 | Exception-safe automatic-GC capture guard and capture-state restoration | TransformerEngine `869f99c` `graph.py` lines 87–102 (Apache-2.0), strengthened with `finally` restoration for graph-context and public-wrapper exceptions |
| C5 | Canonical ordered-only warmup and capture backbone with synthetic one-chunk schedule; outstanding training outputs use TE's `per_fwd_outputs`/`per_callable_*_idx` naming | TransformerEngine `869f99c` ordered loops and PR #2831 full-schedule warmup semantics, with the legacy no-order implementation removed; the independently introduced last-consumer behavior was revalidated against PR #3427 commit `698cd802939f3b459c30b1ffa43d5ab21ad3e166` |
| C6 | Explicit graph-safe CUDA generators, default/extra state restoration, and registration across graph groups | PyTorch 2.13 public `CUDAGraph.register_generator_state` contract (BSD-3-Clause) and TransformerEngine `869f99c` `graph.py` lines 478–483 and 1603–1635 (Apache-2.0), generalized to a pure-torch public interface |
| C7 | Global warmup hooks, four capture-time hook kinds, strict simplified validation, and `_hooks.py` helper boundary | TransformerEngine PR #2831 fixed commit `9ad510399a71b2273a35f1caba9393ff771fcc82`; final `graph.py` retains TE's `_run_warmup_forward` and `_run_warmup_backward` names, signatures, and call sites while hook normalization maps to `_hooks.py` |
| C8 | Uniform training-state validation, forward-only inference capture, immediate inference-warmup output release, and zero-warmup boundary | TransformerEngine `869f99c` training/inference boundaries (history: TE #1355 and #1095) plus PR #3427 commit `698cd802939f3b459c30b1ffa43d5ab21ad3e166`, preserving PyTorch plain-callable support and adding an explicit inference-backward diagnostic |
| C9 | `sample_kwargs`, positional/keyword pytree flattening, and replay structure validation | TransformerEngine `869f99c` `graph.py` keyword-input path (history: TE #945), with project-owned strict Tensor-leaf and structure diagnostics |
| C10 | `retain_graph_in_backward` capture policy | TransformerEngine issue #1345, fixed commit `a132ac499d3b388b6fe658dfda03829a06edc3c3`; retained in TE `869f99c` (Apache-2.0) |
| C11 | backward-based gradient harvesting, recompute support, `None` output leaves, and stable unused-parameter filtering | TE #2518 fixed commit `324be3324278723bd8f66196ed1ccac29b94bd7f` and TE #2657 fixed commit `8ebb47e5997d4fbfe3c9fddfa5b40e6a268368d8`; retained in TE `869f99c` (Apache-2.0), with project-owned exception-safe restoration and gradient-set diagnostics |
| C12 | Public multi-chunk and multi-microbatch ordered schedules with chunk-major invocation layout | TransformerEngine ordered graph work from #575 fixed commit `73f8d90b2f8377c05510410fd87b096b74611749`, #1233 fixed commit `ae393e81cd2b0da291888974f3c33d3793371c0f`, and #1234 fixed commit `64891899aad14f3451cf2b09b685a927395a113b`; retained in TE `869f99c`, with the project-owned synthetic path replacing TE's legacy no-order branch and real schedules preserving C5's PR #3427 last-consumer lifetime |
| C13 | Lifetime-safe returned parameter gradients and explicit aliasing opt-out | TransformerEngine PR #2937 fixed commit `cd25689560dd3564cca44d89149ffc009c23153b`; retained in TE `869f99c` `graph.py` lines 459–474, 868–875, and 1107–1116 (Apache-2.0), exposing only `clone_param_grads_on_return=True` |
| C14 | Static input/output reuse, weak references, grad-output deduplication, clone-aware lifetimes, and capture-local strong-reference release | TransformerEngine #1234 fixed commit `64891899aad14f3451cf2b09b685a927395a113b`, #1992 fixed commit `e950ceb0ad5be6997a71f0e0c10c9e4a3786d692`, #2018 fixed commit `06947e87b5511f8ad69ccd00286de9227f0fad24`, #2426 fixed commit `50352325811043208f5b2a5edbb941ca560df2d0`, and PR #3427 commit `d2c99f3a9dab1c2c25115adc84b2d2cac1df5bc1`; TE's weak-reference helpers map to `_buffers.py`, while pytree-aware signatures are project adaptations. |
| C15 | Replay-time stream and event synchronization for forward and backward graphs | TransformerEngine #2435 fixed commit `bba7bf6a4101e150d1aaf9278608385214d09684`; retained in TE `869f99c` `graph.py` lines 1035–1169 (Apache-2.0), with project-owned early rejection of reserved capture-time keyword names. |
| C16 | Idempotent, terminal per-invocation `reset()`, static-state release, and uniform forward/backward/eager-fallback rejection | TransformerEngine #2367 fixed commit `262c184eb8331dcb50037477881900e46bd5c5f2` plus PR #3427 fixed commit `a3f1d527a9fd879ba7133505814a289b3b2da9c7` (Apache-2.0). |

## TE branch additions

| Commit | Adds | Source |
|--------|------|--------|
| B0 | Version-bounded `[te]` extra, lazy import, and fail-fast adapter in `_te.py` | Project-owned (BSD-3-Clause); compatibility target is the TE 2.19 release oracle at `869f99c` |
| B1 | Import-free delayed weight-gradient graph capture/replay, fused-operation discovery, replay accumulation/reduction hooks, reset/reuse integration, graph-safe generator registration, and strict fractional schedule half-steps | TransformerEngine #1948 fixed commit `6273cede50f50f6e48314fddb9d22da2d16ef871`, #1951 fixed commit `e0204fbbe0ee048d8372e1f7fe17adcf6da3fdc9`, #2376 fixed commit `b3c25057405fc35d10be8109b635696e341ccf86`, and #2614 fixed commit `2894e4931cfafe767018a94bade958f046ad635d` as retained in TE `869f99c`, plus PR #3427's terminal reset contract at `a3f1d527a9fd879ba7133505814a289b3b2da9c7` (Apache-2.0). The import-free duck-typed boundary, strict one-to-one `-N.5` schedule diagnostics, deferred full-schedule half-step capture, extension of C6 generator registration to `backward_dw` graph groups, and delayed-wgrad graph/module snapshot release are project-owned extensions; synthetic `_order=None` retains TE's immediate-after-backward behavior. |
| B2 | Five current quantization controls, per-module graph-aware autocast, default recipes, cached quantized parameters, first-microbatch replay control, and backward amax updates | TransformerEngine `869f99c` `graph.py` lines 145–151, 374–376, 1035–1041, 1101, 1124–1135, and 1336–1617 plus quantization state-manager PR #3015 fixed commit `fc92624bc89b7625bf50c5a454d7d6bec9d180e8` (Apache-2.0). TE-derived option normalization maps to `_quantization.py`; lazy runtime loading and omission of deprecated aliases are project-owned boundaries. |
| B3 | Automatic discovery and identity merge of generator-valued TE graph-safe RNG tracker states | TransformerEngine `869f99c` `graph.py` lines 477–484 and 1602–1636 plus `distributed.py` graph-safe tracker contracts (Apache-2.0). `_te_state.py` maps only TE's `get_all_rng_states()` publication into C6 `_rng.py`; core owns default/explicit state lifetime and all graph registration. Lazy already-loaded-runtime detection, tensor-form legacy-state filtering, no-object-scan behavior, and graceful tracker-API fallback are project-owned boundaries. |
| B4 | TE base-module and BasicOperation DelayedScaling state save/restore, participating-module tracking, replay-time recipe/group/global-buffer preparation, and reset-time participating-module release | TransformerEngine `869f99c` `graph.py` lines 26–28, 519–550, 1187–1261, 1286–1333, 1564, and 1642 plus its `module/base.py`, `ops/op.py`, `ops/fuser.py`, and quantization state-manager contracts (Apache-2.0). TE-derived helpers map to `_te_state.py`; exact metadata restoration, module-tree diagnostics, lazy graph-runtime loading, preserving plain-callable behavior when TE is already loaded, and integrating participating-module lifetime with PR #3427's terminal reset contract are project-owned boundaries. |
| R0 | Final `0.2.0` package metadata, end-user installation docs, package CI, release-gated trusted-publishing workflow, and artifact consistency checks | Project-owned release layer (BSD-3-Clause); no runtime behavior change. Creating a tag, GitHub Release, or PyPI publication remains a separate operation. |

## Inherited baseline limitations

- Re-graphing an already-graphed module chains forward wrappers.
- Duplicate module objects overwrite their own `forward` attributes.
- CPU sample tensors are diagnosed only when CUDA capture begins.
- Negative `num_warmup_iters` behaves as an empty Python range.
- Requires-grad sample inputs must be leaves or explicitly retain their gradients.
- Requires-grad tensors captured only through a closure are outside the isolated
  static input surface.
- Explicit schedules must be replayed in the same invocation order used for
  capture; returned wrappers are indexed by chunk, microbatch, then layer.
- With `clone_param_grads_on_return=False`, returned parameter gradients alias
  static graph buffers and must be consumed before another replay.
- Static-buffer reuse signatures intentionally omit stride and `requires_grad`,
  matching TE; compatible samples must agree on both in practice.
- Weak-reference reconstruction supports TE `869f99c`'s limited dtype set and
  assumes contiguous CUDA storage.
- With `num_warmup_iters=0`, unused module parameters cannot be discovered and
  filtered before capture; callables using delayed weight gradients also
  require at least one warmup iteration so their protocol can be discovered.
- `cuda_graph_stream` and `cuda_graph_event` are reserved for replay control and
  cannot be sampled callable keyword arguments. Event-based cross-stream return
  synchronization requires an external CUDA event recorded inside the graph.
- Resetting and then recapturing a module graphed without explicit `_order` is
  unsupported because its `forward` remains the retired graph wrapper.
- Delayed weight-gradient callables require each explicit backward step to be
  followed by its matching `-N.5` half-step before that chunk's next backward.
  Missing, duplicate, or misplaced half-steps are rejected during the first
  warmup iteration.
- Delayed weight-gradient discovery follows TE's direct-module and
  fused-basic-op protocols; unrelated callable internals are intentionally not
  traversed.
- Attached `backward_dw` and `reset` attributes shadow module methods with the
  same names.
- Buffer reuse can overwrite a shared grad-output buffer if another backward is
  captured between a dgrad and its wgrad half-step.
- A callable captured in training and later driven in evaluation can retain
  delayed weight-gradient state from the training graph.
- `is_first_microbatch` is reserved for cached-quantized-parameter replay
  control and cannot be a sampled callable keyword. When caching is enabled,
  every replay must provide it as a boolean.
- Quantized graph replay must execute under the TE autocast regime expected by
  the captured modules. Capture temporarily replaces each participating module
  class's `__call__`; that replacement is process-global for the duration of
  synchronous capture and is restored before the helper returns or raises.
- Explicit or TE tracker generators added after capture are not registered
  with existing graphs. Reset and recapture after changing either set; each
  graph retains only the generators active during its construction. Custom
  generators outside TE's tracker are never discovered automatically.
- With `num_warmup_iters=0`, B4 cannot discover which TE submodules actually
  participated, so replay does not refresh their recipe/group metadata or
  global amax-buffer registration.
- Previously uninitialized TE operations with quantizers retain the
  capture-created FP8 tensor objects required by the captured graphs and
  replay-time global buffers.
