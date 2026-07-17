# graphed-callables

An extended, TransformerEngine-compatible superset of
`torch.cuda.make_graphed_callables`.

This repository maintains baseline-specific stacked branches:

- `torch2.13/core` is the pure-PyTorch implementation and never imports
  TransformerEngine.
- `torch2.13/core+te2.19` adds optional TransformerEngine integration on top of
  the exact `core` tip.

The runtime implementation is not present yet. C1 pins complete, reference-only
snapshots of PyTorch v2.13.0 and the TransformerEngine 2.19 graph oracle at
PR #3427 head `a3f1d527a9fd879ba7133505814a289b3b2da9c7`. That PR is based on the exact
same `graph.py` blob as commit `869f99c47d5773e3dbf4a85d4cc8679c4e050089`.
Importing the package never loads those snapshots.

## Development

PyTorch 2.13 and Python 3.10 or newer are required.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

See `PROVENANCE.md` for the commit-by-commit source map.
