# graphed-callables

An extended, TransformerEngine-compatible superset of
`torch.cuda.make_graphed_callables`.

This repository maintains baseline-specific stacked branches:

- `torch2.13/core` is the pure-PyTorch implementation and never imports
  TransformerEngine.
- `torch2.13/core+te2.19` adds optional TransformerEngine integration on top of
  the exact `core` tip.

This C0 scaffold establishes packaging, licensing, and CI for the new stack.
Runtime implementation and pinned upstream snapshots are added by later
feature commits, so importing the package at this layer exposes only its
development version.

## Development

PyTorch 2.13 and Python 3.10 or newer are required.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

See `PROVENANCE.md` for the commit-by-commit source map.
