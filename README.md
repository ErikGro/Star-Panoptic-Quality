# Star Panoptic Quality (StarPQ) - Official Implementation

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
- [x] Refactor to use instance id map for segments
- [ ] Add threshold filtering
- [ ] Add handling of void label
- [ ] Add Notebook illustrating algorithm visually
- [x] We need to be able to compute/query Semantic Quality scores from StarPQ result
- [x] Add 1D integration tests
- [ ] Add usage example to README
- [ ] Add wrapper code to support COCO formatted panoptic segmentation maps
- [ ] Create performance tests for computing StarPQ on set of segmentation maps
- [ ] Add plot module which takes an array of StarPQResult objects and plots e.g. distributions
