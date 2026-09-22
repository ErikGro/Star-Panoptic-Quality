# Panoptic Component Quality (PCQ) - Officical Implementation

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync # create the environment from uv.lock
```

Run checks:

```bash
uv run ruff check .        # lint
uv run ruff format .       # format
uv run pyrefly check       # type check
uv run pytest              # tests
```
