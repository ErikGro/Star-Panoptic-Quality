"""Plot PCQ over the prediction offset of every sample_2_shift frame, for each lambda config."""

from itertools import product
from pathlib import Path

from matplotlib.figure import Figure
from parse_asset import load_sample

from panoptic_component_quality import GroundTruthMap, PCQResult, PredictionMap, evaluate_pcq

FRAMES_DIR = Path(__file__).resolve().parent / "assets" / "sample_2_shift"
OUTPUT_PATH = FRAMES_DIR / "pcq_curves.png"
LAMBDAS = (0, 1)

# Categorical slots 1-4 and light chart chrome of the dataviz reference palette.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"


def evaluate_frame(path: Path) -> PCQResult:
    sample = load_sample(path)
    return evaluate_pcq(
        GroundTruthMap(sample.ground_truth_instance_map),
        PredictionMap(sample.prediction_instance_map),
    )


def main() -> None:
    frames = sorted(FRAMES_DIR.glob("frame_*.png"))
    # create_shift_sequence moves the preds down 1 pixel per frame and ends at offset 0.
    offsets = list(range(len(frames) - 1, -1, -1))
    # The lambdas only weight FP and FN, so each frame is matched once and rescored per config.
    results = [evaluate_frame(path) for path in frames]

    figure = Figure(figsize=(8, 4.5), dpi=200, facecolor=SURFACE)
    axes = figure.add_subplot(facecolor=SURFACE)

    configs = product(LAMBDAS, LAMBDAS)
    for color, (lambda_split, lambda_merge) in zip(SERIES_COLORS, configs, strict=True):
        pcq = [
            result.with_lambdas(lambda_split=lambda_split, lambda_merge=lambda_merge).pcq
            for result in results
        ]
        # Dashed on top: the curves coincide wherever a frame has no merge component.
        axes.plot(
            offsets,
            pcq,
            color=color,
            linewidth=1.5,
            linestyle="--" if lambda_merge else "-",
            solid_capstyle="round",
            zorder=3 if lambda_merge else 2,
            label=f"λ_split = {lambda_split}, λ_merge = {lambda_merge}",
        )
        axes.plot(0, pcq[-1], "o", color=color, markersize=5, markeredgecolor=SURFACE, zorder=4)
        axes.annotate(
            f"{pcq[-1]:.3f}",
            (0, pcq[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=SECONDARY_INK,
            annotation_clip=False,
        )

    # Reversed so the curves read left to right in the same order as the GIF frames.
    axes.set_xlim(offsets[0], 0)
    axes.set_ylim(0, 1)
    axes.set_xlabel("Prediction offset above the original layout (px)", color=SECONDARY_INK)
    axes.set_ylabel("PCQ", color=SECONDARY_INK)
    axes.set_title("PCQ while the predictions slide onto the references", loc="left", color=INK)

    axes.grid(axis="y", color=GRIDLINE, linewidth=0.75)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED_INK, labelcolor=SECONDARY_INK, labelsize=8)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(BASELINE)

    legend = axes.legend(loc="upper left", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(SECONDARY_INK)

    figure.savefig(OUTPUT_PATH, facecolor=SURFACE, bbox_inches="tight")


if __name__ == "__main__":
    main()
