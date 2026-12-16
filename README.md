# pyrisio

Python wrapper for [risio](https://github.com/jcranney/risio) rust library.

## Development

Development is most easily done by creating a `uv`-managed virtual environment:
```bash
uv sync
source .venv/bin/activate
```
and then locally building the package to the sourced virtual environment:
```bash
maturin develop --release --generate-stubs
```

Note that this generates the stubs required for type hints in python, automatically generated from the rust function signatures.

Typically, I will experiment with the package using scripts in the `./test` directory, but canonically this directory should contain actual tests to be run (e.g.) with `pytest`:

```bash
pytest --cov=python tests/ --cov-report html
```
