"""Animate QUERY_SAMPLE_2: predictions slide down 1 pixel per frame from a non-overlapping start."""

import math
import urllib.parse
from pathlib import Path

import numpy as np
from create_assets import ALPHA, OUTPUT_SCALE, PADDING, QUERY_SAMPLE_2, circle_mask, decode_circles
from PIL import Image

OUTPUT_DIR = Path(__file__).resolve().parent / "assets" / "sample_2_shift"
GIF_PATH = OUTPUT_DIR / "sample_2_shift.gif"
FRAME_DURATION_MS = 30
FINAL_HOLD_MS = 1500  # keep the original layout on screen before the GIF loops


def start_offset(refs: np.ndarray, preds: np.ndarray) -> int:
    """Smallest upward shift in scene pixels that lifts every pred clear of every ref."""
    dx = preds[:, None, 0] - refs[None, :, 0]
    dy = preds[:, None, 1] - refs[None, :, 1]
    radius_sum = preds[:, None, 2] + refs[None, :, 2]
    # Only horizontally overlapping pairs can touch. They need a vertical gap of sqrt(s² - dx²).
    overlapping = np.abs(dx) < radius_sum
    needed = dy[overlapping] + np.sqrt(radius_sum[overlapping] ** 2 - dx[overlapping] ** 2)
    return math.ceil(needed.max(initial=0))


def render_frame(
    refs: np.ndarray, preds: np.ndarray, x_coordinates: np.ndarray, y_coordinates: np.ndarray
) -> np.ndarray:
    """RGBA image in the style of create_assets: red preds, blue refs, uniform alpha."""
    image = np.zeros((y_coordinates.shape[0], x_coordinates.shape[0], 4), dtype=np.uint8)
    image[..., 3] = ALPHA
    image[circle_mask(preds, x_coordinates, y_coordinates), 0] = 255  # red
    image[circle_mask(refs, x_coordinates, y_coordinates), 2] = 255  # blue
    return image


def main() -> None:
    query = urllib.parse.parse_qs(QUERY_SAMPLE_2)
    refs = decode_circles(query["refs"][0])
    preds = decode_circles(query["preds"][0])
    start = start_offset(refs, preds)

    # One canvas for all frames: it covers the preds at both ends of their path.
    all_circles = np.vstack((refs, preds, preds - [0, start, 0]))
    min_corner = (all_circles[:, :2] - all_circles[:, 2:]).min(axis=0) - PADDING
    max_corner = (all_circles[:, :2] + all_circles[:, 2:]).max(axis=0) + PADDING
    width, height = np.ceil((max_corner - min_corner) * OUTPUT_SCALE).astype(int)

    x_coordinates = min_corner[0] + (np.arange(width) + 0.5) / OUTPUT_SCALE
    y_coordinates = (min_corner[1] + (np.arange(height) + 0.5) / OUTPUT_SCALE)[:, None]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale_frame in OUTPUT_DIR.glob("frame_*.png"):
        stale_frame.unlink()

    # GIF has no partial alpha, so its frames are flattened onto white.
    white = Image.new("RGBA", (width, height), "white")
    gif_frames = []
    for index, offset in enumerate(range(start, -1, -1)):
        shifted_preds = preds - [0, offset, 0]
        frame = Image.fromarray(render_frame(refs, shifted_preds, x_coordinates, y_coordinates))
        frame.save(OUTPUT_DIR / f"frame_{index:03d}.png")
        gif_frames.append(Image.alpha_composite(white, frame).convert("RGB"))

    durations = [FRAME_DURATION_MS] * (len(gif_frames) - 1) + [FINAL_HOLD_MS]
    gif_frames[0].save(
        GIF_PATH, save_all=True, append_images=gif_frames[1:], duration=durations, loop=0
    )


if __name__ == "__main__":
    main()
