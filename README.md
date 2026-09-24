# Panoptic Component Quality (PCQ) - Officical Implementation

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync # create the environment from uv.lock
```

Run checks:

```bash
uv run ruff format .       # format
uv run ruff check --fix .  # lint
uv run pyrefly check       # type check
uv run pytest              # tests
```

## TODOs
- [ ] Refactor to use instance id map for segments
- [ ] Add threshold filtering
- [ ] We need to be able to compute/query Semantic Quality scores from PCQ Result
- [ ] Add 1D integration tests
- [ ] Add usage example to README
- [ ] Add wrapper code to support COCO formatted panoptic segmentation maps
- [ ] Create performance tests for computing pcq on set of segmentation maps
- [ ] Add plot module which takes an array of PCQResult objects and plots e.g. distributions
