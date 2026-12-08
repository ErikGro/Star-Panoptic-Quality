# Star Panoptic Quality (StarPQ) - Official Implementation
Accompanying Implementation for the manuscript [https://arxiv.org/abs/2611.27913v1](https://arxiv.org/abs/2611.27913v1).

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

The only dependency of the core metric module is numpy.

## Usage

StarPQ scores one class at a time. Each input is an `int32` label map of the same shape, where
`0` is background and each positive id marks one segment. Wrap the ground truth in
`GroundTruthMap` and the prediction in `PredictionMap`.

The example below comes from [`example/simple_example.ipynb`](example/simple_example.ipynb),
which also shows the input image.

```python
from StarPQ import GroundTruthMap, PredictionMap, evaluate_StarPQ, format_report

result = evaluate_StarPQ(
    GroundTruthMap(ground_truth_instance_map),
    PredictionMap(prediction_instance_map),
)
print(format_report(result))
```

```text
# Metrics: StarPQ = SQ x RQ
StarPQ = 0.397  (SQ = 0.595, RQ = 0.667, λ_split = 1, λ_merge = 1, star_threshold = 0)
components: 3 (clean = 1, split = 1, merge = 1)
unmatched ground truth segments: 0
unmatched prediction segments: 0

# Components: ground-truth ↔ prediction groups, sorted by smallest ground-truth label
0. CleanComponent: ground_truth = 1 prediction = 2
1. SplitComponent: ground_truth = 2 predictions = [3, 4, 5]
2. MergeComponent: ground_truths = [3, 4] prediction = 1

# Overlap table: pixel counts, ground-truth rows x prediction columns, 0 = background
gt\pred      0     1      2     3     4     5
      0  30470  8247    713     0     0     0
      1   3014     0  12469     0     0     0
      2   6421     0      0  1544  1898  4071
      3      0  1810      0     0     0     0
      4      0  5703      0     0     0     0
```

### Reading the result

```python
result.StarPQ, result.sq, result.rq  # 0.397, 0.595, 0.667: StarPQ = SQ x RQ
result.TP, result.FP, result.FN  # 3, 2, 1: RQ = TP / (TP + 0.5 x FP + 0.5 x FN)
result.components  # frozenset of CleanComponent | SplitComponent | MergeComponent
result.to_json()  # all metrics and counts as a JSON-serialisable dict

# Rescore the same components without recomputing them. With lambda_split = 0 the split's
# two extra predictions are forgiven: RQ = 3 / (3 + 0.5 x 1) = 0.857
result.with_lambdas(lambda_split=0, lambda_merge=1).rq
```

### Options

- `lambda_merge`, `lambda_split` (default `1`) weight the extra ground truths of a merge (FN)
  and the extra predictions of a split (FP). At `1` every segment is charged exactly once, which
  is directly comparable to panoptic quality. At `0` these extra segments are not charged.
- `instance_lambda_merge`, `instance_lambda_split` override the two lambdas for single
  ground-truth segments, keyed by segment id.
- `GroundTruthMap(labels, void=mask)` leaves void pixels out of every IoU. An unmatched
  prediction that lies mostly in the void is not counted as a false positive.
- `star_threshold` (default `0`) removes every component whose IoU is at or below the
  threshold and leaves its segments unmatched.
- `heuristic=True` replaces the optimal component selection with the simpler root-star baseline.

`evaluate_pq` and `evaluate_global_iou` take the same two maps and compute the panoptic quality
and global IoU baselines.


### Acknowledgement - Please cite when referenced in your work/research

```
@misc{großkopf2026starpanopticqualityselectively,
      title={Star Panoptic Quality: Selectively Evaluating Split and Merged Instances}, 
      author={Erik Großkopf and Paula Tamara Buzduga and Hendrik Möller and Florian Kofler},
      year={2026},
      eprint={2611.27913},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.27913}, 
}
```
