# graphed-callables

An extended, TransformerEngine-compatible superset of
`torch.cuda.make_graphed_callables`.

This repository maintains baseline-specific stacked branches:

- `torch2.13/core` is the pure-PyTorch implementation and never imports
  TransformerEngine.
- `torch2.13/core+te2.19` adds optional TransformerEngine integration on top of
  the exact `core` tip.

## Implemented through C2

- Complete reference-only snapshots of PyTorch v2.13.0 and the
  TransformerEngine 2.19 graph oracle at PR #3427 head `a3f1d527`, based on
  the unchanged `869f99c` graph blob.
- A standalone extraction of PyTorch v2.13.0
  `torch.cuda.make_graphed_callables`, changed only to use public
  `torch.cuda.graph_pool_handle` and `torch.cuda.CUDAGraph` symbols.
- Differential CUDA output/gradient/error tests against the native helper,
  including the inherited cyclic-GC capture hazard as explicit evidence.

No TE-shaped wrapper, ordered extension, capture-state API, or optional TE
runtime exists at this layer.

## Development

PyTorch 2.13 and Python 3.10 or newer are required.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

See `PROVENANCE.md` for the commit-by-commit source map.
