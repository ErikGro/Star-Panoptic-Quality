"""Plot StarPQ per lambda config and PQ over the offsets of the sample_2_shift PNG frames.

Run from example/: python -m utility.plot_shift
"""

from pathlib import Path

from StarPQ import GroundTruthMap, PredictionMap

from .parse_asset import load_sample
from .shift_plot import PlotConfig, plot_shift_sequence
from .shift_sequence import ShiftSequence

FRAMES_DIR = Path(__file__).resolve().parent / "assets" / "image_shift"
OUTPUT_PATH = FRAMES_DIR / "StarPQ_curves.png"
MAX_OFFSET: int | None = 100  # px above the original layout, None = plot every frame


def label_maps(path: Path) -> tuple[GroundTruthMap, PredictionMap]:
    sample = load_sample(path)
    return (
        GroundTruthMap(sample.ground_truth_instance_map),
        PredictionMap(sample.prediction_instance_map),
    )


def main() -> None:
    # create_shift_sequence moves the preds down 1 pixel per frame and ends at offset 0, so
    # the frames in reverse order ascend from offset 0.
    frames = sorted(FRAMES_DIR.glob("frame_*.png"), reverse=True)
    sequence = ShiftSequence.score(range(len(frames)), map(label_maps, frames))
    figure = plot_shift_sequence(sequence, PlotConfig(dpi=300, max_offset=MAX_OFFSET))
    figure.savefig(OUTPUT_PATH, bbox_inches="tight")


if __name__ == "__main__":
    main()
