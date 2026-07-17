# graphed-callables

An extended, TE-compatible superset of `torch.cuda.make_graphed_callables`.

This is a standalone repository maintained as two stacked branches:

- **`core`** is the pure-PyTorch base and never imports TransformerEngine.
- **`te`** builds on `core` with optional TE-parity integrations.

**Status:** C1 package scaffold with byte-pinned PyTorch v2.11 and
TransformerEngine v2.16 reference snapshots. The public graphing API has not
landed yet. See `PROVENANCE.md` for the baselines and commit map.

## Layers

- **`core`** — planned generic enhancements on the PyTorch `v2.11.0` baseline:
  `sample_kwargs`, parameter-grad lifetime fix, capture-time/warmup hooks,
  `retain_graph_in_backward`, recompute-compatible backward harvesting,
  inference-mode graphing, interleaved pipeline capture (`_order`), static
  buffer reuse, replay stream/event control, graph `reset()`.
- **`te`** — planned TE-parity stack: `backward_dw` (import-free protocol), FP8/FP4
  recipe options, TE RNG tracker, TE module-state save/restore.

## Install

```bash
pip install -e .
```

## Tests

```bash
python -m pytest -q
```
