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

## Commit map

| Commit | Adds | Source |
|--------|------|--------|
| C0 | package scaffold, TE-independence guards | project-owned (BSD-3-Clause) |
| C1 | upstream reference snapshots + licenses | PyTorch `v2.11.0` (BSD-3-Clause) and TE `v2.16` (Apache-2.0) |

## Recorded decisions

- **TE #2092 GC-disable capture wrapper: dropped.** It works around a PyTorch
  bug fixed upstream by pytorch#161037, which predates the `v2.11.0` baseline.
  Verify capture-time GC safety at C2; revive as a small `core` commit only if
  that verification fails.
