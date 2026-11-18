"""Plot StarPQ for several lambda configs, PQ and the global IoU, or the RQ of StarPQ and PQ
and StarPQ's SQ, over the offsets of a ShiftSequence.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import AutoLocator

from utility.sequence import ShiftSequence

matplotlib.rc("font", family="Times New Roman", weight="400")

type LambdaConfig = tuple[float, float]  # (lambda_split, lambda_merge)

# Categorical slots of the dataviz reference palette. Each series has its own color, so it
# keeps that color when other series are hidden.
LAMBDA_COLORS: dict[LambdaConfig, str] = {
    (0, 0): "#0072B2",
    (0, 1): "#E69F00",  # eb6834
    (1, 0): "#E69F00",  # 1baf7a
    (1, 1): "#009E73",
}
PQ_COLOR = "#e87ba4"
EXTRA_LAMBDA_COLORS = ("#008300", "#6250d6", "#e34948")  # other lambda values, in order

# Light chart chrome of the same palette.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
TEXT_INK = "#000000"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Every categorical slot is taken, so the instance-agnostic baseline is a neutral dotted
# reference line rather than a ninth hue.
IOU_COLOR = SECONDARY_INK
# SQ is the same for every lambda config, so it takes a neutral color rather than a lambda's.
SQ_COLOR = INK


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
    offsets: list[float],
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
        linewidth=2,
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
    # figure.set_facecolor("#e8eef6")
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
        plot_curve(
            axes,
            offsets,
            StarPQ,
            color=color,
            linestyle="-",
            zorder=3 if lambda_merge else 2,
            label=(
                rf"StarPQ, $\lambda_{{\mathrm{{split}}}} = {lambda_split:g}$, "
                rf"$\lambda_{{\mathrm{{merge}}}} = {lambda_merge:g}$"
            ),
            value_side=value_side,
        )

    if config.show_pq:
        pq = [result.pq for result in sequence.pq_results]
        plot_curve(
            axes,
            offsets,
            pq,
            color=PQ_COLOR,
            linestyle="dashed",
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

    style_axes(axes, offsets, config, zero_side, far_side, legend=bool(metrics))
    return figure


def plot_rq_and_sq(sequence: ShiftSequence, config: PlotConfig | None = None) -> Figure:
    """StarPQ's RQ for each lambda config, PQ's RQ and StarPQ's SQ over the offset of the
    predictions. SQ is drawn once, as the lambdas only charge surplus segments in RQ.
    show_StarPQ and show_iou have no effect here.
    """

    config = config or PlotConfig()
    zero_side, far_side = ("right", "left") if config.reverse_x else ("left", "right")
    value_side = zero_side if config.value_labels else None
    offsets = list(sequence.offsets)

    figure = Figure(figsize=config.figure_size, dpi=config.dpi, facecolor=SURFACE)
    axes = figure.add_subplot(facecolor=SURFACE)

    for (lambda_split, lambda_merge), color in zip(
        config.lambda_configs, lambda_colors(config.lambda_configs), strict=True
    ):
        rq = [
            result.with_lambdas(lambda_split=lambda_split, lambda_merge=lambda_merge).rq
            for result in sequence.StarPQ_results
        ]
        plot_curve(
            axes,
            offsets,
            rq,
            color=color,
            linestyle="-",
            zorder=3 if lambda_merge else 2,
            label=(
                rf"RQ (StarPQ) $\lambda_{{\mathrm{{split}}}} = {lambda_split:g}$, "
                rf"$\lambda_{{\mathrm{{merge}}}} = {lambda_merge:g}$"
            ),
            value_side=value_side,
        )

    sq = [result.sq for result in sequence.StarPQ_results]
    plot_curve(
        axes,
        offsets,
        sq,
        color=SQ_COLOR,
        linestyle=":",
        zorder=2,
        label="SQ (StarPQ) any λ",
        value_side=value_side,
    )

    if config.show_pq:
        pq_rq = [result.rq for result in sequence.pq_results]
        plot_curve(
            axes,
            offsets,
            pq_rq,
            color=PQ_COLOR,
            linestyle="dashed",
            zorder=2,
            label="RQ (PQ)",
            value_side=value_side,
        )

    style_axes(axes, offsets, config, zero_side, far_side, legend=True)
    return figure


def style_axes(
    axes: Axes,
    offsets: list[float],
    config: PlotConfig,
    zero_side: Literal["left", "right"],
    far_side: Literal["left", "right"],
    *,
    legend: bool,
) -> None:
    """Offsets on the x-axis, scores on a y-axis at the far end from offset 0."""

    x_max = offsets[-1] if config.max_offset is None else min(config.max_offset, offsets[-1])
    # max(..., 1) keeps the limits apart when the only frame is offset 0.
    x_limit = max(x_max, 1)
    x_limits = (0, x_limit)
    axes.set_xlim(x_limits[::-1] if config.reverse_x else x_limits)
    if config.reverse_x:
        # Offset 0 stays on the right, but the labels count the pixels moved from the left
        # edge, so they ascend from left to right. Ticks outside the limits would widen them.
        pixels_moved = [
            value for value in AutoLocator().tick_values(0, x_limit) if 0 <= value <= x_limit
        ]
        axes.set_xticks(
            [x_limit - value for value in pixels_moved],
            [f"{value:g}" for value in pixels_moved],
        )
    axes.set_ylim(config.y_limits)
    axes.set_xlabel("Horizontal shift Δx (px)", color=TEXT_INK, fontsize=20)
    axes.set_ylabel("Score", color=TEXT_INK, fontsize=20)

    axes.grid(color=GRIDLINE, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=TEXT_INK, color=TEXT_INK, labelsize=16)
    axes.yaxis.set_ticks_position(far_side)
    axes.yaxis.set_label_position(far_side)
    for side in ("top", zero_side):
        axes.spines[side].set_visible(False)
    for side in ("bottom", far_side):
        axes.spines[side].set_color(BASELINE)

    if legend:
        # axes_legend = axes.legend(loc=f"upper {far_side}", frameon=False, fontsize=16)
        # for text in axes_legend.get_texts():
        #     text.set_color(TEXT_INK)

        axes_legend = axes.legend(loc=f"upper {far_side}", frameon=False, fontsize=16)
        for text in axes_legend.get_texts():
            text.set_color(TEXT_INK)
        for handle in axes_legend.legend_handles:
            handle.set_linewidth(3.5)
