# Examples

Notebooks that show StarPQ on concrete cases, and a simulation of instances that split and merge
over time.

## Running

From the repository root:

```bash
uv sync  # also installs what the notebooks need
```

Then open a notebook with `example/` as the working directory.

## Contents

```text
simple_example.ipynb                the Usage example of the main README: a clean, a split and a merge component
bipartite_example.ipynb             each pipeline step as a bipartite graph; exact vs. heuristic
expert_disagreement_example.ipynb   instance lambdas derived from three expert annotations
shift_sequence_example.ipynb        StarPQ, PQ and global IoU as a prediction slides onto the reference
split_merge_metaballs.ipynb         seeded instances that split and merge over time, interactive viewer
utility/                            loading, scenes, simulation and plotting for the notebooks
utility/scripts/                    regenerate the assets and figures, run from the repo root
```

## Splits and merges over time

![One metaball run: cells divide and tumors fuse, with split and merge events outlined](utility/assets/split_merge/split_merge_metaballs.gif)

`split_merge_metaballs.ipynb` simulates instances as a metaball field. Cells divide (splits) and
tumors grow and fuse (merges). Both processes can be switched on and off, and every run is
seeded. Instances are the connected components of each frame. Each pair of consecutive frames
is scored with StarPQ, the earlier frame as the ground truth and the later one as the
prediction, and every split or merge component is an event. Its new instances are outlined:
splits in orange and solid, merges in blue and dashed. The strip below marks every event over
time. In the notebook, a viewer with checkboxes, a seed, a frame slider and a play button runs
any setting.

The GIF shows seed 0 with both processes on. To regenerate it:

```bash
uv run example/utility/scripts/render_split_merge_gif.py
```
