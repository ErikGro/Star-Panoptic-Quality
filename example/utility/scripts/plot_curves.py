"""Plot StarPQ per lambda config and PQ over the offsets of the image shift scene, and in
a second figure StarPQ's RQ and SQ with both lambdas at 0 and at 1, next to PQ's RQ.

The scene is scored in memory at SUBPIXELS offsets per pixel. The PNG frames of render_frames
are 1 px apart and give the same scores at whole pixels.

Run from the repo root: uv run example/utility/scripts/plot_curves.py
"""

from utility.plots import PlotConfig, plot_rq_and_sq, plot_shift_sequence
from utility.sequence import ASSETS_DIR, evaluate_image_shift_sequence

OUTPUT_DIR = ASSETS_DIR / "image_shift"
OUTPUT_PATH = OUTPUT_DIR / "shift_score_plot.png"
RQ_SQ_OUTPUT_PATH = OUTPUT_DIR / "shift_score_plot_rq.png"
MAX_OFFSET: int | None = 125  # px left of the original layout, None = plot every frame
SUBPIXELS = 2  # scored offsets per px, so a jump in a score is 1/2 px wide in the plot


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sequence = evaluate_image_shift_sequence(subpixels=SUBPIXELS)
    figure = plot_shift_sequence(
        # sequence, PlotConfig(dpi=300, max_offset=MAX_OFFSET, lambda_configs=((0, 0), (1, 1)))
        sequence,
        PlotConfig(dpi=300, max_offset=MAX_OFFSET),
    )
    figure.savefig(OUTPUT_PATH, bbox_inches="tight", pad_inches=0, transparent=True)

    rq_sq_figure = plot_rq_and_sq(
        sequence, PlotConfig(dpi=300, max_offset=MAX_OFFSET, lambda_configs=((0, 0), (1, 1)))
    )
    rq_sq_figure.savefig(RQ_SQ_OUTPUT_PATH, bbox_inches="tight", pad_inches=0, transparent=True)


if __name__ == "__main__":
    main()
