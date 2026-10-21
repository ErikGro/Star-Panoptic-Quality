"""Render reference (blue) and predicted (red) circles from a shared scene URL query string.

Run from the repo root: uv run example/utility/scripts/render_sample.py
"""

import urllib.parse
from pathlib import Path

import numpy as np
from PIL import Image

from utility.samples import encode_masks

# Must match scene.ts: encodeCircles normalizes x by width, y by height, and r by width.
SCENE_WIDTH = 600
SCENE_HEIGHT = 360

PADDING = 12  # scene pixels around the union of all circles
OUTPUT_SCALE = 1.0  # output pixels per scene pixel
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "assets" / "sample_1.png"

QUERY_SAMPLE_1 = """refs=0.225%2C0.503%2C0.04%3B0.533%2C0.583%2C0.117%3B0.776%2C0.586
%2C0.111%3B0.312%2C0.63%2C0.071&preds=0.279%2C0.581%2C0.118%3B0.512%2C0.583
%2C0.108%3B0.731%2C0.497%2C0.037%3B0.762%2C0.66%2C0.06%3B0.821%2C0.51%2C0.041"""


def decode_circles(encoded: str) -> np.ndarray:
    """Mirror of decodeCircles in the TS code: (N, 3) rows of x, y, r in scene pixels."""
    normalized = np.array([circle.split(",") for circle in encoded.split(";")], dtype=float)
    return normalized * np.array([SCENE_WIDTH, SCENE_HEIGHT, SCENE_WIDTH])


def circle_mask(
    circles: np.ndarray, x_coordinates: np.ndarray, y_coordinates: np.ndarray
) -> np.ndarray:
    """True wherever a pixel center lies inside any of the circles."""
    return np.any(
        [(x_coordinates - x) ** 2 + (y_coordinates - y) ** 2 <= r**2 for x, y, r in circles],
        axis=0,
    )


def main() -> None:
    query = urllib.parse.parse_qs(QUERY_SAMPLE_1)
    refs = decode_circles(query["refs"][0])
    preds = decode_circles(query["preds"][0])
    all_circles = np.vstack((refs, preds))

    min_corner = (all_circles[:, :2] - all_circles[:, 2:]).min(axis=0) - PADDING
    max_corner = (all_circles[:, :2] + all_circles[:, 2:]).max(axis=0) + PADDING
    width, height = np.ceil((max_corner - min_corner) * OUTPUT_SCALE).astype(int)

    # Scene coordinates of each pixel center; the same step on both axes keeps circles round.
    x_coordinates = min_corner[0] + (np.arange(width) + 0.5) / OUTPUT_SCALE
    y_coordinates = (min_corner[1] + (np.arange(height) + 0.5) / OUTPUT_SCALE)[:, None]

    image = encode_masks(
        circle_mask(preds, x_coordinates, y_coordinates),
        circle_mask(refs, x_coordinates, y_coordinates),
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
