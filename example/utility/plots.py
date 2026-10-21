"""Plot StarPQ for several lambda configs, PQ and the global IoU over the offsets of a
ShiftSequence.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from utility.sequence import ShiftSequence

type LambdaConfig = tuple[float, float]  # (lambda_split, lambda_merge)

# Categorical slots of the dataviz reference palette. Each series has its own color, so it
# keeps that color when other series are hidden.
LAMBDA_COLORS: dict[LambdaConfig, str] = {
    (0, 0): "#2a78d6",
    (0, 1): "#eb6834",
    (1, 0): "#1baf7a",
    (1, 1): "#eda100",
}
PQ_COLOR = "#e87ba4"
EXTRA_LAMBDA_COLORS = ("#008300", "#6250d6", "#e34948")  # other lambda values, in order

# Light chart chrome of the same palette.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Every categorical slot is taken, so the instance-agnostic baseline is a neutral dotted
# reference line rather than a ninth hue.
IOU_COLOR = SECONDARY_INK


@dataclass(frozen=True)
class PlotConfig:
    lambda_configs: tuple[LambdaConfig, ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
    show_StarPQ: bool = True
    show_pq: bool = True
    show_iou: bool = True  # global IoU, the instance-agnostic foreground overlap
    reverse_x: bool = True  # offset 0 on the right, where the animation ends
    max_offset: int | None = None  # truncates the x-axis to hide the start of the animation
    y_limits: tuple[float, float] = (0.0, 1.0)
    value_labels: bool = True  # an end dot and the value at offset 0 on each curve
    figure_size: tuple[float, float] = (8.0, 4.5)
    dpi: int = 150


def lambda_colors(lambda_configs: Sequence[LambdaConfig]) -> list[str]:
    """Fixed colors for the four corner configs. Other configs take the extra slots in order."""

    extra = iter(EXTRA_LAMBDA_COLORS)
    colors: list[str] = []
    for lambda_config in lambda_configs:
        color = LAMBDA_COLORS.get(lambda_config) or next(extra, None)
        if color is None:
            raise ValueError(
                f"at most {len(EXTRA_LAMBDA_COLORS)} lambda configs outside {{0, 1}} x {{0, 1}}"
            )
        colors.append(color)
    return colors


def plot_curve(
    axes: Axes,
    offsets: list[int],
    values: list[float],
    *,
    color: str,
    linestyle: str,
    zorder: int,
    label: str,
    value_side: Literal["left", "right"] | None,
) -> None:
    """A curve over ascending offsets. With `value_side`, also an end dot and the value at
    offset 0, the original layout.
    """

    axes.plot(
        offsets,
        values,
        color=color,
        linewidth=1.5,
        linestyle=linestyle,
        solid_capstyle="round",
        zorder=zorder,
        label=label,
    )
    if value_side is None:
        return

    axes.plot(0, values[0], color=color, markersize=5, markeredgecolor=SURFACE, zorder=4)
    # axes.annotate(
    #     f"{values[0]:.3f}",
    #     (0, values[0]),
    #     xytext=(8 if value_side == "right" else -8, 0),
    #     textcoords="offset points",
    #     ha="left" if value_side == "right" else "right",
    #     va="center",
    #     fontsize=8,
    #     color=SECONDARY_INK,
    #     annotation_clip=False,
    # )


def join_names(names: Sequence[str]) -> str:
    """The names as a list in prose: A, A and B, A, B and C."""

    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def plot_shift_sequence(sequence: ShiftSequence, config: PlotConfig | None = None) -> Figure:
    """StarPQ for each lambda config, PQ and the global IoU over the offset of the predictions."""

    config = config or PlotConfig()
    # The y-axis goes to the far end from offset 0, so the value labels at offset 0 have room.
    zero_side, far_side = ("right", "left") if config.reverse_x else ("left", "right")
    value_side = zero_side if config.value_labels else None
    offsets = list(sequence.offsets)

    figure = Figure(figsize=config.figure_size, dpi=config.dpi, facecolor=SURFACE)
    axes = figure.add_subplot(facecolor=SURFACE)

    if config.show_iou:
        iou = [result.iou for result in sequence.iou_results]
        plot_curve(
            axes,
            offsets,
            iou,
            color=IOU_COLOR,
            linestyle=":",
            zorder=2,
            label="Global IoU",
            value_side=value_side,
        )

    lambda_configs = config.lambda_configs if config.show_StarPQ else ()
    for (lambda_split, lambda_merge), color in zip(
        lambda_configs, lambda_colors(lambda_configs), strict=True
    ):
        StarPQ = [
            result.with_lambdas(lambda_split=lambda_split, lambda_merge=lambda_merge).StarPQ
            for result in sequence.StarPQ_results
        ]
        # Dashed on top: the curves coincide wherever a frame has no merge component.
        plot_curve(
            axes,
            offsets,
            StarPQ,
            color=color,
            linestyle="dashed",
            zorder=3 if lambda_merge else 2,
            label=f"StarPQ, λ_split = {lambda_split:g}, λ_merge = {lambda_merge:g}",
            value_side=value_side,
        )

    if config.show_pq:
        pq = [result.pq for result in sequence.pq_results]
        plot_curve(
            axes,
            offsets,
            pq,
            color=PQ_COLOR,
            linestyle="-",
            zorder=2,
            label="PQ",
            value_side=value_side,
        )

    metrics = [
        name
        for name, shown in (
            ("StarPQ", lambda_configs),
            ("PQ", config.show_pq),
            ("IoU", config.show_iou),
        )
        if shown
    ]
    # axes.set_title(
    #     f"{join_names(metrics) or 'No metric'} while the predictions slide onto the references",
    #     loc="left",
    #     color=INK,
    # )

    x_max = offsets[-1] if config.max_offset is None else min(config.max_offset, offsets[-1])
    # max(..., 1) keeps the limits apart when the only frame is offset 0.
    x_limits = (0, max(x_max, 1))
    axes.set_xlim(x_limits[::-1] if config.reverse_x else x_limits)
    axes.set_ylim(config.y_limits)
    axes.set_xlabel("Vertical prediction offset (px)", color=SECONDARY_INK)
    axes.set_ylabel("Score", color=SECONDARY_INK)

    axes.grid(color=GRIDLINE, linewidth=0.75)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED_INK, labelcolor=SECONDARY_INK, labelsize=8)
    axes.yaxis.set_ticks_position(far_side)
    axes.yaxis.set_label_position(far_side)
    for side in ("top", zero_side):
        axes.spines[side].set_visible(False)
    for side in ("bottom", far_side):
        axes.spines[side].set_color(BASELINE)

    if metrics:
        legend = axes.legend(loc=f"upper {far_side}", frameon=False, fontsize=10)
        for text in legend.get_texts():
            text.set_color(SECONDARY_INK)

    return figure
