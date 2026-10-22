"""Plot StarPQ per lambda config and PQ over the offsets of the image_shift PNG frames, and in
a second figure StarPQ's RQ and SQ with both lambdas at 0 and at 1, next to PQ's RQ.

Run from the repo root: uv run example/utility/scripts/plot_curves.py
"""

from pathlib import Path

from StarPQ import GroundTruthMap, PredictionMap
from utility.plots import PlotConfig, plot_rq_and_sq, plot_shift_sequence
from utility.samples import load_sample
from utility.sequence import ASSETS_DIR, ShiftSequence

FRAMES_DIR = ASSETS_DIR / "image_shift"
OUTPUT_PATH = FRAMES_DIR / "shift_score_plot.png"
RQ_SQ_OUTPUT_PATH = FRAMES_DIR / "shift_score_plot_rq.png"
MAX_OFFSET: int | None = 125  # px left of the original layout, None = plot every frame


def label_maps(path: Path) -> tuple[GroundTruthMap, PredictionMap]:
    sample = load_sample(path)
    return (
        GroundTruthMap(sample.ground_truth_instance_map),
        PredictionMap(sample.prediction_instance_map),
    )


def main() -> None:
    # render_frames moves the preds right 1 pixel per frame and ends at offset 0, so
    # the frames in reverse order ascend from offset 0.
    frames = sorted(FRAMES_DIR.glob("frame_*.png"), reverse=True)
    sequence = ShiftSequence.score(range(len(frames)), map(label_maps, frames))
    figure = plot_shift_sequence(
        # sequence, PlotConfig(dpi=300, max_offset=MAX_OFFSET, lambda_configs=((0, 0), (1, 1)))
        sequence, PlotConfig(dpi=300, max_offset=MAX_OFFSET)
    )
    figure.savefig(OUTPUT_PATH, bbox_inches='tight', pad_inches=0, transparent=True)

    rq_sq_figure = plot_rq_and_sq(
        sequence, PlotConfig(dpi=300, max_offset=MAX_OFFSET, lambda_configs=((0, 0), (1, 1)))
    )
    rq_sq_figure.savefig(RQ_SQ_OUTPUT_PATH, bbox_inches="tight", pad_inches=0, transparent=True)


if __name__ == "__main__":
    main()
