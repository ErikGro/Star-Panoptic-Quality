"""Track the connected components of a simulated sequence, detect where they split or merge,
and browse the frames in an ipywidgets viewer.

A simulation only returns, per frame, the signed distance to the instance outlines. The
foreground is where it is at least 0, and instances are its connected components. Every event
comes from how the components of consecutive frames overlap, so a highlighted event is exactly
what a connected-component evaluation sees. The distance near an outline gives each pixel's
coverage, which anti-aliases the rendered edges.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Literal

import ipywidgets as widgets
import numpy as np
import numpy.typing as npt
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure
from scipy.ndimage import binary_dilation, grey_dilation

from StarPQ import SegmentLabels
from utility.samples import label_instances

# (frames, height, width), the signed distance to the outlines in pixels, >= 0 inside
type Fields = npt.NDArray[np.float32]
type Coverage = npt.NDArray[np.uint8]  # (frames, height, width), FULL_COVERAGE = fully inside
type Simulate = Callable[[int, bool, bool], Fields]  # (seed, splits, merges) -> fields

type EventKind = Literal["split", "merge", "split_and_merge", "appear", "vanish"]

HIGHLIGHT_FRAMES = 3  # an event stays outlined for this many frames, fading out
GOLDEN_RATIO_CONJUGATE = 0.618034  # hue step that keeps consecutive track colors apart
FULL_COVERAGE = 255
MAX_CACHED_RUNS = 4  # a 384 x 384 run holds about 90 MB of track maps and coverage
FIGURE_DPI = 120
FIGURE_WIDTH = 7.5  # inches, 900 px at FIGURE_DPI
TIMELINE_HEIGHT = 1.5  # inches
OUTLINE_REACH = 2  # px around the children in which their outline is traced
MUTED_INK = "#898781"
SURFACE = "#fcfcfb"


@dataclass(frozen=True)
class Event:
    frame: int  # the first frame that shows the new topology
    kind: EventKind
    parent_tracks: tuple[int, ...]  # tracks in frame - 1
    child_tracks: tuple[int, ...]  # tracks in frame, all new


@dataclass(frozen=True)
class Lineage:
    track_maps: SegmentLabels  # (frames, height, width), 0 = background, > 0 = track id
    events: tuple[Event, ...]


@dataclass(frozen=True)
class Run:
    lineage: Lineage
    coverage: Coverage


@dataclass(frozen=True)
class EventStyle:
    label: str
    color: str
    line_style: str
    marker: str
    timeline_row: int


# Color and line style both encode the kind, so the outlines stay apart without color vision.
EVENT_STYLES: dict[EventKind, EventStyle] = {
    "split": EventStyle("split", "#E69F00", "solid", "^", 2),
    "merge": EventStyle("merge", "#0072B2", "dashed", "v", 1),
    "split_and_merge": EventStyle("split + merge", "#CC79A7", "dotted", "D", 0),
}


def label_sequence(masks: npt.NDArray[np.bool_]) -> SegmentLabels:
    if masks.ndim != 3:
        raise ValueError(f"expected (frames, height, width) masks, got shape {masks.shape}")
    return np.stack([label_instances(mask)[0] for mask in masks])


def overlap_groups(
    previous_labels: SegmentLabels, labels: SegmentLabels
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """The connected groups of the bipartite graph whose edges are overlapping components of
    two frames, as (previous labels, current labels). Components without overlap form a group
    with an empty other side. Assumes consecutive labels 1 to n, as label_instances gives.
    """

    num_previous, num_current = int(previous_labels.max()), int(labels.max())
    both = (previous_labels > 0) & (labels > 0)
    keys = np.unique(previous_labels[both].astype(np.int64) * (num_current + 1) + labels[both])
    previous_ids, current_ids = np.divmod(keys, num_current + 1)

    # Union-find over the nodes: previous label p is node p - 1, current label c is node
    # num_previous + c - 1.
    parents = list(range(num_previous + num_current))

    def root(node: int) -> int:
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for previous_id, current_id in zip(previous_ids.tolist(), current_ids.tolist(), strict=True):
        parents[root(previous_id - 1)] = root(num_previous + current_id - 1)

    groups: dict[int, tuple[list[int], list[int]]] = {}
    for previous_id in range(1, num_previous + 1):
        groups.setdefault(root(previous_id - 1), ([], []))[0].append(previous_id)
    for current_id in range(1, num_current + 1):
        groups.setdefault(root(num_previous + current_id - 1), ([], []))[1].append(current_id)
    return [(tuple(previous), tuple(current)) for previous, current in groups.values()]


def event_kind(num_parents: int, num_children: int) -> EventKind:
    match num_parents, num_children:
        case 0, _:
            return "appear"
        case _, 0:
            return "vanish"
        case 1, _:
            return "split"
        case _, 1:
            return "merge"
        case _:
            return "split_and_merge"


def track_lineage(label_maps: SegmentLabels) -> Lineage:
    """A component that overlaps exactly one component of the previous frame, and is its only
    overlap, continues that track. Every other component starts a new track, and its overlap
    group becomes an event.
    """

    first_labels = label_maps[0]
    label_to_track = np.arange(int(first_labels.max()) + 1, dtype=np.int32)
    track_maps = [label_to_track[first_labels]]
    next_track = len(label_to_track)
    events: list[Event] = []

    for frame in range(1, len(label_maps)):
        previous_labels, labels = label_maps[frame - 1], label_maps[frame]
        previous_label_to_track = label_to_track
        label_to_track = np.zeros(int(labels.max()) + 1, dtype=np.int32)
        for previous_group, group in overlap_groups(previous_labels, labels):
            parent_tracks = tuple(int(previous_label_to_track[label]) for label in previous_group)
            if len(previous_group) == 1 and len(group) == 1:
                label_to_track[group[0]] = parent_tracks[0]
                continue
            child_tracks = tuple(range(next_track, next_track + len(group)))
            next_track += len(group)
            label_to_track[list(group)] = child_tracks
            kind = event_kind(len(parent_tracks), len(child_tracks))
            events.append(Event(frame, kind, parent_tracks, child_tracks))
        track_maps.append(label_to_track[labels])

    return Lineage(np.stack(track_maps), tuple(events))


def coverage_of(fields: Fields) -> Coverage:
    """The share of each pixel inside an outline. A pixel whose center lies d px inside is
    covered by about d + 0.5, so coverage >= 1/2 is exactly the foreground.
    """

    return np.round(np.clip(fields + 0.5, 0, 1) * FULL_COVERAGE).astype(np.uint8)


def simulate_run(simulate: Simulate, seed: int, splits: bool, merges: bool) -> Run:
    fields = simulate(seed, splits, merges)
    return Run(track_lineage(label_sequence(fields >= 0)), coverage_of(fields))


def format_events(events: tuple[Event, ...]) -> str:
    if not events:
        return "no events"
    return "\n".join(
        f"frame {event.frame:4d}  {event.kind:<16} tracks {list(event.parent_tracks)} → "
        f"{list(event.child_tracks)}"
        for event in events
    )


def track_colors(max_track: int) -> npt.NDArray[np.float64]:
    """Light fill colors indexed by track id, white for the background."""

    hues = (np.arange(max_track + 1) * GOLDEN_RATIO_CONJUGATE) % 1.0
    hsv = np.stack([hues, np.full_like(hues, 0.45), np.full_like(hues, 0.92)], axis=1)
    colors = hsv_to_rgb(hsv)
    colors[0] = 1.0
    return colors


def frame_rgb(run: Run, frame: int) -> npt.NDArray[np.float64]:
    """Each track in its color, blended with the white background by pixel coverage."""

    track_map = run.lineage.track_maps[frame]
    # Pixels just outside an outline are partly covered and take the neighbouring track's color.
    colored = np.where(track_map > 0, track_map, grey_dilation(track_map, size=(3, 3)))
    colors = track_colors(int(run.lineage.track_maps.max()))[colored]
    alpha = run.coverage[frame][..., None] / FULL_COVERAGE
    return 1.0 - alpha + alpha * colors


def frame_summary(lineage: Lineage, frame: int) -> str:
    track_map = lineage.track_maps[frame]
    num_instances = len(np.unique(track_map[track_map > 0]))
    events_now = Counter(event.kind for event in lineage.events if event.frame == frame)
    summary = "".join(f" · {count} {kind}" for kind, count in events_now.items())
    return f"frame {frame} / {len(lineage.track_maps) - 1} · {num_instances} instances{summary}"


def draw_image(run: Run, frame: int, figure_width: float = FIGURE_WIDTH) -> Figure:
    """The frame edge to edge, with the events of the last HIGHLIGHT_FRAMES frames outlined."""

    rgb = frame_rgb(run, frame)
    height, width = rgb.shape[:2]
    figure = Figure(figsize=(figure_width, figure_width * height / width), dpi=FIGURE_DPI)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.imshow(rgb, interpolation="bilinear")
    axes.set_axis_off()

    track_map = run.lineage.track_maps[frame]
    for event in run.lineage.events:
        age = frame - event.frame
        style = EVENT_STYLES.get(event.kind)
        if style is None or not 0 <= age < HIGHLIGHT_FRAMES:
            continue
        # A child that has already split or merged again is gone from this frame.
        children = np.isin(track_map, event.child_tracks)
        if not children.any():
            continue
        alpha = 1.0 - 0.6 * age / HIGHLIGHT_FRAMES
        # Tracing the coverage instead of the binary mask follows the smooth outline. Near the
        # children only, so a neighbour closer than OUTLINE_REACH is not outlined with them.
        near_children = binary_dilation(children, iterations=OUTLINE_REACH)
        axes.contour(
            np.where(near_children, run.coverage[frame], 0),
            levels=[FULL_COVERAGE / 2],
            colors=[style.color],
            linestyles=style.line_style,
            linewidths=2.2,
            alpha=alpha,
        )
        rows, columns = np.nonzero(children)
        axes.annotate(
            style.label,
            (float(columns.mean()), float(rows.min())),
            xytext=(0, 4),
            textcoords="offset points",
            color=style.color,
            alpha=alpha,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    return figure


def draw_timeline(lineage: Lineage, frame: int, figure_width: float = FIGURE_WIDTH) -> Figure:
    """Every event over time, one row per kind, and a line at the current frame."""

    figure = Figure(
        figsize=(figure_width, TIMELINE_HEIGHT),
        dpi=FIGURE_DPI,
        facecolor=SURFACE,
        layout="constrained",
    )
    axes = figure.add_subplot(facecolor=SURFACE)
    for kind, style in EVENT_STYLES.items():
        frames = [event.frame for event in lineage.events if event.kind == kind]
        axes.scatter(
            frames, [style.timeline_row] * len(frames), marker=style.marker, color=style.color, s=28
        )
    axes.axvline(frame, color=MUTED_INK, linewidth=1)
    axes.set_xlim(-0.5, len(lineage.track_maps) - 0.5)
    axes.set_ylim(-0.7, len(EVENT_STYLES) - 0.3)
    axes.set_yticks(
        [style.timeline_row for style in EVENT_STYLES.values()],
        [style.label for style in EVENT_STYLES.values()],
    )
    for tick_label, style in zip(axes.get_yticklabels(), EVENT_STYLES.values(), strict=True):
        tick_label.set_color(style.color)
    axes.set_xlabel("frame")
    axes.spines[["top", "right"]].set_visible(False)
    return figure


def figure_png(figure: Figure) -> bytes:
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def build_viewer(
    simulate: Simulate, seed: int = 0, splits: bool = True, merges: bool = True
) -> widgets.VBox:
    """Checkboxes for the two processes, a seed, and a frame slider with a play button.

    The last MAX_CACHED_RUNS settings stay cached, so scrubbing only redraws. Frame and
    timeline are PNG image widgets stretched to the output width. They need no matplotlib
    backend and do not flicker on redraw.
    """

    splits_box = widgets.Checkbox(value=splits, description="splits (cells divide)")
    merges_box = widgets.Checkbox(value=merges, description="merges (tumors grow and fuse)")
    seed_box = widgets.IntText(value=seed, description="seed")
    frame_slider = widgets.IntSlider(value=0, min=0, max=0, description="frame")
    play = widgets.Play(value=0, min=0, max=0, interval=150, description="play")
    widgets.jslink((play, "value"), (frame_slider, "value"))
    status = widgets.HTML()
    title = widgets.HTML()
    image = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
    timeline = widgets.Image(format="png", layout=widgets.Layout(width="100%"))

    runs: dict[tuple[int, bool, bool], Run] = {}

    def current_run() -> Run:
        settings = (seed_box.value, splits_box.value, merges_box.value)
        if settings not in runs:
            status.value = "simulating…"
            runs[settings] = simulate_run(simulate, *settings)
            status.value = f"{len(runs[settings].lineage.events)} events"
            while len(runs) > MAX_CACHED_RUNS:
                del runs[next(iter(runs))]
        return runs[settings]

    def redraw() -> None:
        run = current_run()
        frame = frame_slider.value
        title.value = frame_summary(run.lineage, frame)
        image.value = figure_png(draw_image(run, frame))
        timeline.value = figure_png(draw_timeline(run.lineage, frame))

    def on_settings_change(_change: object) -> None:
        last_frame = len(current_run().lineage.track_maps) - 1
        play.max = last_frame
        frame_slider.max = last_frame
        redraw()

    def on_frame_change(_change: object) -> None:
        redraw()

    for control in (splits_box, merges_box, seed_box):
        control.observe(on_settings_change, names="value")
    frame_slider.observe(on_frame_change, names="value")
    on_settings_change(None)

    return widgets.VBox(
        [
            widgets.HBox([splits_box, merges_box]),
            widgets.HBox([seed_box, status]),
            widgets.HBox([play, frame_slider]),
            title,
            image,
            timeline,
        ]
    )
