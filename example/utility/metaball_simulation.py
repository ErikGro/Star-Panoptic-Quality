"""Splits and merges in an implicit metaball field.

Each instance is a set of Gaussian kernels. The foreground is where their summed field
F(x) = sum of w * exp(-|x - c|^2 / (2 sigma^2)) reaches 1. A lone kernel at its division size
becomes two kernels of half weight at the same spot, so the field is unchanged at first. The
two move apart and the neck between them thins until it pinches off (splits). Kernels grow,
and the fields of neighbouring instances add up to a bridge before their outlines would touch
(merges). The shapes are organic, and an event happens wherever the field's topology changes.

Lengths are in simulation units, which are pixels at render_scale 1. A higher render_scale
renders the same simulation on a finer grid.
"""

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from utility.longitudinal import Fields

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]

NOT_SEPARATING = -1
THRESHOLD = 1.0  # the foreground is where the field reaches this value
KERNEL_CUTOFF = 4.0  # sigmas; beyond this a kernel adds less than w * e^-8 to the field
DAUGHTER_OFFSET = 0.25  # units between a daughter and its parent's center, gives the split axis
REPULSION_ITERATIONS = 10  # separating pairs move rigidly and take half of a shift
FUSION_OVERLAP = 2.0  # units; fusing kernels are pulled this deep into each other's reach
PLACEMENT_ATTEMPTS = 10_000


@dataclass(frozen=True)
class MetaballSimulationConfig:
    shape: tuple[int, int] = (192, 192)  # in simulation units
    render_scale: int = 2  # render pixels per simulation unit
    num_frames: int = 120
    num_initial_kernels: int = 8
    initial_sigma_range: tuple[float, float] = (3.0, 4.5)
    # A lone kernel covers a disc of radius sigma * sqrt(2 ln w). Daughters start at half the
    # weight, which has to stay above THRESHOLD, or a daughter would vanish.
    full_weight: float = 4.0
    sigma_growth: float = 0.04  # units of sigma per frame
    weight_recovery: float = 0.04  # weight per frame, until full_weight
    division_sigma_range: tuple[float, float] = (5.0, 6.0)  # drawn per kernel
    max_sigma: float = 8.5  # fused tumors stop growing here
    max_kernels: int = 40  # no more divisions beyond this
    speed: float = 0.35  # units per frame of the random walk
    velocity_persistence: float = 0.9  # 0 = jittery, towards 1 = straight paths
    attraction: float = 0.03  # units per frame towards the nearest other instance, merges only
    separation_speed: float = 0.5  # units per frame each daughter moves away from its sibling
    separation_gap: float = 5.0  # units of reach gap at which daughters stop moving apart
    contact_margin: float = 1.5  # units; kernels this close may bridge once rasterized
    min_gap: float = 3.0  # units kept between instances that must not fuse

    def __post_init__(self) -> None:
        if self.render_scale < 1:
            raise ValueError(f"render_scale must be at least 1, got {self.render_scale}")
        if self.full_weight / 2 <= THRESHOLD:
            raise ValueError(f"full_weight must exceed {2 * THRESHOLD}, got {self.full_weight}")


@dataclass(frozen=True)
class Kernels:
    centers: FloatArray  # (n, 2) as row, column
    sigmas: FloatArray
    weights: FloatArray
    velocities: FloatArray  # (n, 2)
    groups: IntArray  # kernels of one group are fused and move rigidly
    division_sigmas: FloatArray
    siblings: IntArray  # id shared by two daughters still moving apart, else NOT_SEPARATING


def simulate_metaballs(
    seed: int, splits: bool, merges: bool, config: MetaballSimulationConfig | None = None
) -> Fields:
    """Per frame, the signed distance to the instance outlines in render pixels, positive
    inside. See rasterize.
    """

    config = config or MetaballSimulationConfig()
    rng = np.random.default_rng(seed)
    kernels = initial_kernels(config, rng)
    frames = [rasterize(kernels, config.shape, config.render_scale)]
    for _ in range(config.num_frames - 1):
        kernels = grow(kernels, splits, merges, config)
        if splits:
            kernels = divide(kernels, config, rng)
        kernels = move(kernels, merges, config, rng)
        kernels = fuse(kernels, config) if merges else repel(kernels, config)
        kernels = end_separations(kernels, config)
        frames.append(rasterize(kernels, config.shape, config.render_scale))
    return np.stack(frames)


def extent(sigmas: FloatArray, weights: FloatArray) -> FloatArray:
    """The radius a lone kernel covers."""

    return sigmas * np.sqrt(2 * np.log(weights / THRESHOLD))


def reach(sigmas: FloatArray, weights: FloatArray) -> FloatArray:
    """Two equal kernels at a distance of twice their reach bridge exactly: the field between
    them is 2w * exp(-reach^2 / (2 sigma^2)) = THRESHOLD. Summing the reaches of unequal kernels
    approximates their bridging distance.
    """

    return sigmas * np.sqrt(2 * np.log(2 * weights / THRESHOLD))


def initial_kernels(config: MetaballSimulationConfig, rng: np.random.Generator) -> Kernels:
    """Rejection sampling, with room between the kernels so nothing bridges in frame 0."""

    count = config.num_initial_kernels
    sigmas = rng.uniform(*config.initial_sigma_range, size=count)
    weights = np.full(count, config.full_weight)
    reaches, extents = reach(sigmas, weights), extent(sigmas, weights)
    upper = np.array(config.shape, dtype=np.float64) - 1
    centers: list[FloatArray] = []
    for own_reach, own_extent in zip(reaches, extents, strict=True):
        for _ in range(PLACEMENT_ATTEMPTS):
            candidate = rng.uniform(own_extent, upper - own_extent)
            if all(
                np.hypot(*(candidate - center)) >= own_reach + other + 4 * config.min_gap
                for center, other in zip(centers, reaches, strict=False)
            ):
                centers.append(candidate)
                break
        else:
            raise RuntimeError(f"cannot place {count} kernels on {config.shape}")

    return Kernels(
        centers=np.array(centers),
        sigmas=sigmas,
        weights=weights,
        velocities=rng.normal(scale=config.speed, size=(count, 2)),
        groups=np.arange(count),
        division_sigmas=rng.uniform(*config.division_sigma_range, size=count),
        siblings=np.full(count, NOT_SEPARATING),
    )


def grow(kernels: Kernels, splits: bool, merges: bool, config: MetaballSimulationConfig) -> Kernels:
    """Daughters regain their weight. Without merges, sigma grows only up to the division size, so
    instances stay small enough to keep their gap.
    """

    weights = np.minimum(kernels.weights + config.weight_recovery, config.full_weight)
    if not (splits or merges):
        return replace(kernels, weights=weights)
    limit = np.full_like(kernels.sigmas, config.max_sigma) if merges else kernels.division_sigmas
    sigmas = np.minimum(kernels.sigmas + config.sigma_growth, limit)
    return replace(kernels, sigmas=sigmas, weights=weights)


def group_sizes(groups: IntArray) -> IntArray:
    _, group_index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return counts[group_index]


def divide(kernels: Kernels, config: MetaballSimulationConfig, rng: np.random.Generator) -> Kernels:
    """A lone kernel at full weight and its division sigma becomes two daughters of half the weight
    at its center, on a random axis. Fused kernels do not divide.
    """

    ready = (
        (group_sizes(kernels.groups) == 1)
        & (kernels.sigmas >= kernels.division_sigmas)
        & (kernels.weights >= config.full_weight)
        & (kernels.siblings == NOT_SEPARATING)
    )
    room = config.max_kernels - len(kernels.sigmas)
    parents = np.flatnonzero(ready)[: max(room, 0)]
    if parents.size == 0:
        return kernels

    count = parents.size
    angles = rng.uniform(0, np.pi, size=count)
    offsets = DAUGHTER_OFFSET * np.stack([np.sin(angles), np.cos(angles)], axis=1)
    parent_centers = kernels.centers[parents]
    keep = np.ones(len(kernels.sigmas), dtype=bool)
    keep[parents] = False
    sibling_ids = kernels.siblings.max(initial=NOT_SEPARATING) + 1 + np.arange(count)

    return Kernels(
        centers=np.concatenate(
            [kernels.centers[keep], parent_centers - offsets, parent_centers + offsets]
        ),
        sigmas=np.concatenate([kernels.sigmas[keep], np.tile(kernels.sigmas[parents], 2)]),
        weights=np.concatenate([kernels.weights[keep], np.tile(kernels.weights[parents] / 2, 2)]),
        velocities=np.concatenate(
            [kernels.velocities[keep], np.tile(kernels.velocities[parents], (2, 1))]
        ),
        groups=np.concatenate(
            [kernels.groups[keep], kernels.groups.max() + 1 + np.arange(2 * count)]
        ),
        division_sigmas=np.concatenate(
            [kernels.division_sigmas[keep], rng.uniform(*config.division_sigma_range, 2 * count)]
        ),
        siblings=np.concatenate([kernels.siblings[keep], np.tile(sibling_ids, 2)]),
    )


def sibling_partners(siblings: IntArray) -> IntArray:
    """The index of each separating kernel's sibling, -1 for the others."""

    partners = np.full(len(siblings), -1)
    for sibling_id in np.unique(siblings[siblings != NOT_SEPARATING]):
        first, second = np.flatnonzero(siblings == sibling_id)
        partners[first], partners[second] = second, first
    return partners


def motion_groups(kernels: Kernels) -> IntArray:
    """The fused groups, with two separating siblings as one more group. The siblings share
    their random walk and wall corrections, so only their push changes the distance between
    them, and the neck pinches off once instead of flickering.
    """

    return np.where(kernels.siblings == NOT_SEPARATING, kernels.groups, -2 - kernels.siblings)


def pairwise_offsets(centers: FloatArray) -> tuple[FloatArray, FloatArray]:
    """offsets[i, j] points from kernel j to kernel i, distances[i, j] is its length."""

    offsets = centers[:, None, :] - centers[None, :, :]
    return offsets, np.hypot(offsets[..., 0], offsets[..., 1])


def group_mean(values: FloatArray, groups: IntArray) -> FloatArray:
    _, group_index = np.unique(groups, return_inverse=True)
    counts = np.bincount(group_index)
    means = np.stack(
        [np.bincount(group_index, weights=values[:, axis]) / counts for axis in range(2)], axis=1
    )
    return means[group_index]


def wall_correction(
    centers: FloatArray, extents: FloatArray, groups: IntArray, shape: tuple[int, int]
) -> FloatArray:
    """Per kernel, the shift that brings its whole group back inside the canvas."""

    upper = np.array(shape, dtype=np.float64) - 1
    below = np.maximum(extents[:, None] - centers, 0)
    above = np.maximum(centers + extents[:, None] - upper, 0)
    _, group_index = np.unique(groups, return_inverse=True)
    group_below = np.zeros((group_index.max() + 1, 2))
    group_above = np.zeros_like(group_below)
    np.maximum.at(group_below, group_index, below)
    np.maximum.at(group_above, group_index, above)
    return (group_below - group_above)[group_index]


def move(
    kernels: Kernels, merges: bool, config: MetaballSimulationConfig, rng: np.random.Generator
) -> Kernels:
    """A persistent random walk shared by each motion group, plus the daughters' push apart.
    A group that would leave the canvas is shifted back as a whole and bounces off the wall.
    """

    persistence = config.velocity_persistence
    noise = rng.normal(
        scale=config.speed * np.sqrt(1 - persistence**2), size=kernels.velocities.shape
    )
    velocities = persistence * kernels.velocities + noise
    offsets, distances = pairwise_offsets(kernels.centers)
    moving_together = motion_groups(kernels)

    if merges and len(set(kernels.groups.tolist())) > 1:
        other = (kernels.groups[:, None] != kernels.groups[None, :]) & (
            moving_together[:, None] != moving_together[None, :]
        )
        nearest = np.argmin(np.where(other, distances, np.inf), axis=1)
        rows = np.arange(len(nearest))
        towards = -offsets[rows, nearest] / np.maximum(distances[rows, nearest], 1e-9)[:, None]
        velocities = velocities + config.attraction * np.where(
            other.any(axis=1)[:, None], towards, 0
        )
    velocities = group_mean(velocities, moving_together)

    partners = sibling_partners(kernels.siblings)
    separating = np.flatnonzero(partners >= 0)
    push = np.zeros_like(velocities)
    push[separating] = (
        config.separation_speed
        * offsets[separating, partners[separating]]
        / np.maximum(distances[separating, partners[separating]], 1e-9)[:, None]
    )

    centers = kernels.centers + velocities + push
    extents = extent(kernels.sigmas, kernels.weights)
    correction = wall_correction(centers, extents, moving_together, config.shape)
    # Bounce: point the velocity away from the wall that was hit.
    velocities = np.where(correction != 0, np.copysign(velocities, correction), velocities)
    return replace(kernels, centers=centers + correction, velocities=velocities)


def fuse(kernels: Kernels, config: MetaballSimulationConfig) -> Kernels:
    """Kernels of different groups that may bridge once rasterized join their groups. The
    joining group is pulled FUSION_OVERLAP deep into the other's reach, because a bridge about
    one pixel wide would flicker as the group moves on. Two separating siblings do not fuse
    with each other, and a daughter that fuses with anything else stops separating.
    """

    _, distances = pairwise_offsets(kernels.centers)
    reaches = reach(kernels.sigmas, kernels.weights)
    reach_sums = reaches[:, None] + reaches[None, :]
    touching = distances < reach_sums + config.contact_margin
    partners = sibling_partners(kernels.siblings)
    first, second = np.nonzero(np.triu(touching, k=1))
    centers = kernels.centers.copy()
    groups = kernels.groups.copy()
    for i, j in zip(first.tolist(), second.tolist(), strict=True):
        if partners[i] == j or groups[i] == groups[j]:
            continue
        joining = groups == groups[j]
        offset = centers[i] - centers[j]
        distance = float(np.hypot(*offset))
        pull = max(distance - (reach_sums[i, j] - FUSION_OVERLAP), 0.0)
        centers[joining] += offset / max(distance, 1e-9) * pull
        groups[joining] = groups[i]

    siblings = kernels.siblings.copy()
    fused_siblings = np.unique(siblings[(group_sizes(groups) > 1) & (siblings != NOT_SEPARATING)])
    siblings[np.isin(siblings, fused_siblings)] = NOT_SEPARATING
    return replace(kernels, centers=centers, groups=groups, siblings=siblings)


def repel(kernels: Kernels, config: MetaballSimulationConfig) -> Kernels:
    """Pushes kernels whose reaches are closer than min_gap apart, half the shortfall each.
    Separating siblings do not repel each other and take the mean of their pushes, so crowding
    cannot squeeze them back together.
    """

    partners = sibling_partners(kernels.siblings)
    exempt = partners[:, None] == np.arange(len(partners))[None, :]
    moving_together = motion_groups(kernels)
    reaches = reach(kernels.sigmas, kernels.weights)
    reach_sums = reaches[:, None] + reaches[None, :]
    extents = extent(kernels.sigmas, kernels.weights)
    centers = kernels.centers
    for _ in range(REPULSION_ITERATIONS):
        offsets, distances = pairwise_offsets(centers)
        shortfall = reach_sums + config.min_gap - distances
        np.fill_diagonal(shortfall, 0)
        shortfall = np.where(exempt, 0, np.maximum(shortfall, 0))
        directions = offsets / np.maximum(distances, 1e-9)[..., None]
        shifts = 0.5 * (shortfall[..., None] * directions).sum(axis=1)
        centers = centers + group_mean(shifts, moving_together)
        centers = centers + wall_correction(centers, extents, moving_together, config.shape)
    return replace(kernels, centers=centers)


def end_separations(kernels: Kernels, config: MetaballSimulationConfig) -> Kernels:
    """Siblings stop pushing apart once separation_gap lies between their reaches, well after
    the neck has pinched off. From then on they are ordinary neighbours.
    """

    partners = sibling_partners(kernels.siblings)
    separating = np.flatnonzero(partners >= 0)
    if separating.size == 0:
        return kernels
    _, distances = pairwise_offsets(kernels.centers)
    reaches = reach(kernels.sigmas, kernels.weights)
    partner = partners[separating]
    gap = distances[separating, partner] - reaches[separating] - reaches[partner]
    siblings = kernels.siblings.copy()
    siblings[separating[gap >= config.separation_gap]] = NOT_SEPARATING
    return replace(kernels, siblings=siblings)


def to_pixel(coordinate: float, render_scale: int) -> float:
    """Render pixel p is centered on simulation coordinate (p + 0.5) / render_scale - 0.5, so
    every render scale covers the same canvas, and render_scale 1 puts pixel p at p.
    """

    return (coordinate + 0.5) * render_scale - 0.5


def rasterize(
    kernels: Kernels, shape: tuple[int, int], render_scale: int
) -> npt.NDArray[np.float32]:
    """The signed distance to the outline in render pixels, positive inside. (F - THRESHOLD) /
    |grad F| is the first-order distance to the isocontour F = THRESHOLD, and its sign is that
    of F - THRESHOLD, so `distance >= 0` is exactly the thresholded mask.
    """

    render_shape = (shape[0] * render_scale, shape[1] * render_scale)
    field = np.zeros(render_shape)
    for (row, column), sigma, weight in zip(
        kernels.centers, kernels.sigmas, kernels.weights, strict=True
    ):
        radius = KERNEL_CUTOFF * sigma
        top = max(int(to_pixel(row - radius, render_scale)), 0)
        bottom = min(int(to_pixel(row + radius, render_scale)) + 2, render_shape[0])
        left = max(int(to_pixel(column - radius, render_scale)), 0)
        right = min(int(to_pixel(column + radius, render_scale)) + 2, render_shape[1])
        rows = (np.arange(top, bottom)[:, None] + 0.5) / render_scale - 0.5
        columns = (np.arange(left, right)[None, :] + 0.5) / render_scale - 0.5
        squared_distances = (rows - row) ** 2 + (columns - column) ** 2
        field[top:bottom, left:right] += weight * np.exp(-squared_distances / (2 * sigma**2))

    row_gradient, column_gradient = np.gradient(field)
    gradient_norm = np.maximum(np.hypot(row_gradient, column_gradient), 1e-12)
    distance = ((field - THRESHOLD) / gradient_norm).astype(np.float32)
    # Rounding to float32 can turn a tiny negative distance into -0.0, which counts as inside.
    distance[(field < THRESHOLD) & (distance >= 0)] = -np.finfo(np.float32).smallest_subnormal
    return distance
