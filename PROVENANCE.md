# Provenance

## Baseline (`core`) — pinned

- Upstream: PyTorch, official release tag `v2.11.0` (released 2026-03-23).
- Tag commit: `70d99e998b4955e0049d13a98d77ae1b14db1f45`
  (verified via `git ls-remote`, 2026-07-16).
- Source file: `torch/cuda/graphs.py`
  (SHA256 `1f4cf2183a1ef1897787c0dc6d13d5afe3ab57de1dd76bb9345323fd64b742b0`).
- Local snapshot: `src/graphed_callables/_upstream/torch_v2_11_0_cuda_graphs.py`
  (verbatim, hash-pinned by `tests/test_upstream_snapshot.py`; reference-only,
  never imported at runtime).
- License: PyTorch BSD-style license preserved at
  `THIRD_PARTY_LICENSES/LICENSE.pytorch` (from the same `v2.11.0` tag).
- Deployment equivalence: byte-identical to the same file at the NGC container
  torch commit `a6c236b9fd197ecb4a6b15e2614d6a5ca9942513`
  (`nvcr.io/nvidia/pytorch:26.03-py3`, torch `2.11.0a0+a6c236b9fd1`),
  verified 2026-07-16.

## TE reference (for ported features)

- Upstream: NVIDIA/TransformerEngine, tag `v2.16`,
  commit `4220403e831d29e93868f7793693ea83f6b8b05b`.
- Source file: `transformer_engine/pytorch/graph.py`
  (SHA256 `e755f833083e06b8ff89553c952d38b1c7315205dc0ffffe4f142b7183e17fa7`).
- Local snapshot:
  `src/graphed_callables/_upstream/transformer_engine_v2_16_graph.py`
  (verbatim, hash-pinned by `tests/test_upstream_snapshot.py`; reference-only,
  never imported at runtime).
- License: TransformerEngine Apache-2.0 license preserved at
  `THIRD_PARTY_LICENSES/LICENSE.transformerengine` from the same tag.
- Open-PR snapshots are pinned by commit SHA:
  - PR #2937 (wgrad lifetime): `cd25689560dd3564cca44d89149ffc009c23153b`
  - PR #2831 (capture_time_hooks): `9ad510399a71b2273a35f1caba9393ff771fcc82`

## Runtime source map

The main `graph.py` symbol names and wrapper/helper relationship intentionally
track released TE v2.16 so future upstream changes remain portable. Only
self-contained support domains are extracted.

| Runtime file | Responsibility | Upstream mapping |
|--------------|----------------|------------------|
| `graph.py` | Public overloads and `make_graphed_callables`; TE-aligned `_make_graphed_callables` capture/order/replay spine | PyTorch v2.11 and TE v2.16 mappings below |
| `_hooks.py` | Capture-time hook container types and validation | TE PR #2831 and TE v2.16 warmup hooks |
| `_buffers.py` | Static-buffer weak-reference helpers | TE v2.16 `graph.py` (#1234) |
| `_te.py` | Lazy TE 2.16 import and version boundary | Project-owned compatibility adapter |
| `_quantization.py` | Clean released quantization controls and validation | TE v2.16 wrapper, without deprecated aliases |
| `_te_state.py` | RNG registration plus TE/FP8 module-state save, restore, and replay preparation | Released TE v2.16 state contracts |

## Commit map

| Commit | Adds | Source |
|--------|------|--------|
| C0 | package scaffold, TE-independence guards | project-owned (BSD-3-Clause) |
| C1 | upstream reference snapshots + licenses | PyTorch `v2.11.0` (BSD-3-Clause) and TE `v2.16` (Apache-2.0) |
| C2 | standalone `make_graphed_callables` + capture flags | PyTorch `v2.11.0` graphs.py + TE #575 flags (Apache-2.0) |
| C3 | GC guard around capture (revived) | TE #2092 (Apache-2.0) |
| C4 | single ordered backbone; synthetic schedule and size validation | TE `v2.16` ordered capture path (Apache-2.0) |
| C5 | inference capture and zero-warmup boundary | TE `v2.16` (history: #1355 and #1095; Apache-2.0) |
| C6 | `sample_kwargs` pytrees and replay structure guards | TE `v2.16` kwargs path (history: #945; Apache-2.0) plus project-owned validation |
| C7 | lifetime-safe returned parameter gradients | TE PR #2937 @ `cd25689560dd3564cca44d89149ffc009c23153b` (Apache-2.0); public parameter renamed for release |
| C8 | simplified capture-time hooks, global warmup hooks, and full-schedule warmup iterations | TE PR #2831 @ `9ad510399a71b2273a35f1caba9393ff771fcc82` plus TE v2.16 warmup hooks (Apache-2.0); project-reviewed single-argument hook contract |
| C9 | `retain_graph_in_backward` capture policy | TE #1345 @ `a132ac499d3b388b6fe658dfda03829a06edc3c3` (Apache-2.0) |
| C10 | backward-based gradient harvesting and `None` output leaves | TE #2518 @ `324be3324278723bd8f66196ed1ccac29b94bd7f` and TE #2657 @ `8ebb47e5997d4fbfe3c9fddfa5b40e6a268368d8` (Apache-2.0); project-owned strict unused-input checks and exception-safe gradient restoration |
| C11 | multi-chunk, multi-microbatch `_order` scheduling | TE #575 @ `73f8d90fe4f642c1ae86d387cc51d47dc40e6c7b`, #1233 @ `ae393e81ea5816bc0e53af47cf49acc588394ba8`, and #1234 @ `64891899687dacb8293f8dc4ee786e16a47e1c02` as present in TE v2.16 (Apache-2.0); project-owned complete schedule validation and single-backbone no-order compatibility |
| C12 | static input/output reuse, weak references, grad-output deduplication, and unused-parameter filtering | TE #1234 @ `64891899687dacb8293f8dc4ee786e16a47e1c02`, #1992 @ `e950ceb0ad5be6997a71f0e0c10c9e4a3786d692`, #2018 @ `06947e87b5511f8ad69ccd00286de9227f0fad24`, and #2426 @ `50352325811043208f5b2a5edbb941ca560df2d0` (Apache-2.0); project-owned pytree-compatible reuse signatures, flattened-output slot guards, and full-schedule parameter-set stability check |
| C13 | replay-time stream and event synchronization | TE #2435 @ `bba7bf6a4101e150d1aaf9278608385214d09684` as present in TE v2.16 (Apache-2.0); project-owned reserved-name capture validation |
| C14 | per-invocation graph `reset()` | TE #2367 @ `262c184eb8331dcb50037477881900e46bd5c5f2` as present in TE v2.16 (Apache-2.0) |

## TE branch (stacked on `core`)

| Commit | Adds | Source |
|--------|------|--------|
| B0 | version-bounded `[te]` extra, lazy import, and fail-fast adapter | project-owned (BSD-3-Clause); compatibility target is official TE v2.16 |
| B1 | import-free delayed `backward_dw` graphs, half-step order, fused-container discovery, replay hooks, and reset integration | TE #1948 @ `6273cede50f50f6e48314fddb9d22da2d16ef871`, #1951 @ `e0204fbbe0ee048d8372e1f7fe17adcf6da3fdc9`, #2376 @ `b3c25057405fc35d10be8109b635696e341ccf86`, and #2614 @ `2894e4931cfafe767018a94bade958f046ad635d` as present in TE v2.16 (Apache-2.0); project-owned duck-typed boundary, stricter one-to-one schedule diagnostics, and fractional warmup half-steps completing PR #2831 @ `9ad510399a71b2273a35f1caba9393ff771fcc82` |
| B2 | released quantization options, graph autocast, amax update, and cached-weight replay control | official TE v2.16 `graph.py` @ `4220403e831d29e93868f7793693ea83f6b8b05b`, with the initial release deliberately omitting TE's deprecated `fp8_*` aliases; wrapper behavior consolidated by TE #2888 @ `c9035a4854edb67dc896ed0e129e3e7ecbf52251` (Apache-2.0); project-owned lazy optional-TE boundary and fresh-process import-isolation tests |
| B3 | graph-safe TE RNG tracker snapshot, graph registration, restoration, and torch CUDA fallback | official TE v2.16 `graph.py` and `distributed.py` @ `4220403e831d29e93868f7793693ea83f6b8b05b`, including the released graph integration consolidated by TE #2888 @ `c9035a4854edb67dc896ed0e129e3e7ecbf52251` (Apache-2.0); project-owned exceptional-exit restoration and graph-group diagnostics |
| B4 | TE base-module and BasicOperation DelayedScaling state save/restore plus replay-time recipe/group and global-buffer registration | official TE v2.16 `graph.py`, `module/base.py`, `ops/op.py`, and `quantization.py` @ `4220403e831d29e93868f7793693ea83f6b8b05b`, including the released wrapper consolidated by TE #2888 @ `c9035a4854edb67dc896ed0e129e3e7ecbf52251` (Apache-2.0); project-owned exact metadata restoration, module-tree size diagnosis, and per-invocation visited-module filtering |
| R0 | v0.1.0 version, publication metadata, end-user installation docs, CI, GitHub-Release-gated trusted-publishing workflow, and artifact consistency checks | project-owned release layer (BSD-3-Clause); no runtime behavior change |

## Recorded decisions

- **TE #2092 GC-disable capture wrapper: REVIVED.** C2 verification reproduces
  `cudaErrorStreamCaptureInvalidated` on the deployment torch
  (`2.11.0a0+a6c236b9fd1`, NGC 26.03, H100) when a dead graph-holding cycle is
  collected during another capture. The baseline hazard remains an `xfail`
  signal for a future upstream fix. `_graph_context_wrapper` disables cyclic GC
  around every capture site and restores it in `finally`, including exceptional
  exits.

## Inherited upstream limitations

| Behavior | Upstream reference |
|----------|--------------------|
| Re-graphing an already-graphed module chains wrappers and replays the old graph inside capture | torch-native forward swap |
| Duplicate module objects in `callables` both drive the last graph and overwrite attributes | torch-native forward swap |
| CPU sample tensors are not rejected before CUDA capture | torch-native validation behavior |
| Negative `num_warmup_iters` values are accepted as an empty warmup range | torch-native range behavior |
| Requires-grad sample inputs must be leaves or explicitly retain their gradients | TE #2518 backward-based harvesting reads `input.grad`; project-owned early diagnosis |
| Requires-grad tensors captured only through a closure are outside the isolated static input surface | TE #2518 backward-based harvesting |
| Explicit-order graphed invocations must be replayed in the same schedule used for capture | TE v2.16 shared-pool ordered capture contract |
| Existing aliases in sampled tensors share a static buffer even when explicit reuse is disabled | torch-native static input behavior |
| Reuse signatures omit tensor stride and `requires_grad`; compatible invocations must agree on both | TE #1234 sample signature |
| Weak-reference reconstruction supports TE v2.16's limited dtype set and assumes contiguous storage | TE v2.16 `make_weak_ref` contract |
| `num_warmup_iters=0` cannot discover and remove unused module parameters from the autograd input surface | TE #1234 first-warmup filtering |
| `cuda_graph_stream` and `cuda_graph_event` are reserved for replay control and cannot be sampled callable kwargs; cross-boundary event synchronization requires an event created with `external=True` and recorded inside the graph | TE #2435 reserved-kwarg protocol and external-event contract; project-owned early error |
| Resetting and then recapturing a module graphed without explicit `_order` is unsupported because its `forward` remains the retired graph wrapper | torch-native forward replacement plus TE #2367 reset attachment |
| The attached `reset` attribute shadows a module method with the same name | TE #2367 attribute attachment |
| Buffer reuse can overwrite a shared grad-output buffer if another backward is captured between a dgrad and its wgrad half-step | TE #2376 half-step schedule composed with TE #1992 grad-output deduplication |
| A module captured in training and later driven in evaluation can retain delayed-wgrad state from the training graph | TE forward-wrapper training-state behavior plus TE #1948 |
| The attached `backward_dw` attribute shadows a module method with the same name | TE #1948 attribute attachment |
| `is_first_microbatch` is reserved for cached-quantized-weight replay control and cannot be a sampled callable kwarg | TE v2.16 `cache_quantized_params` protocol plus project-owned early reserved-name diagnosis |
| Quantized graph replay must run inside the same released TE autocast regime expected by the captured module; the helper restores its temporary class-level `__call__` wrapper after capture | TE v2.16 quantization wrapper and replay contract |
| TE graph-safe RNG generators added after capture are not registered with existing graphs; reset and recapture after changing the active tracker set | TE v2.16 captures the active `get_all_rng_states()` values once before graph construction |
| `num_warmup_iters=0` cannot discover which TE submodules actually ran, so replay does not refresh their recipe/group metadata or global amax-buffer registration | TE v2.16 warmup-hook discovery |
| Previously uninitialized TE modules with quantizers retain capture-created FP8 tensor state because the captured graph and replay-time global buffers require those static objects | TE v2.16 `save_fp8_tensors` initializes module recipe state before capture |
