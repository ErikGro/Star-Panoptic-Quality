"""Render reference (blue) and predicted (red) circles from a shared scene URL query string."""

import urllib.parse
from pathlib import Path

import numpy as np
from PIL import Image

# Must match scene.ts: encodeCircles normalizes x by width, y by height, and r by width.
SCENE_WIDTH = 600
SCENE_HEIGHT = 360

PADDING = 12  # scene pixels around the union of all circles
OUTPUT_SCALE = 1.0  # output pixels per scene pixel
ALPHA = 255  # round(255 * 0.7)
OUTPUT_PATH = Path(__file__).resolve().parent / "assets" / "sample_2.png"

QUERY_SAMPLE_1 = """refs=0.225%2C0.503%2C0.04%3B0.533%2C0.583%2C0.117%3B0.776%2C0.586
%2C0.111%3B0.312%2C0.63%2C0.071&preds=0.279%2C0.581%2C0.118%3B0.512%2C0.583
%2C0.108%3B0.731%2C0.497%2C0.037%3B0.762%2C0.66%2C0.06%3B0.821%2C0.51%2C0.041"""

QUERY_SAMPLE_2 = """refs=0.204%2C0.456%2C0.092%3B0.435%2C0.464%2C0.117%3B0.621%2C0.474
%2C0.053%3B0.677%2C0.401%2C0.017%3B0.695%2C0.464%2C0.018%3B0.684%2C0.523%2C0.017
%3B0.661%2C0.571%2C0.017&preds=0.231%2C0.457%2C0.069%3B0.432%2C0.473%2C0.108%3B0.64
%2C0.473%2C0.073%3B0.133%2C0.451%2C0.024%3B0.15%2C0.381%2C0.017%3B0.18%2C0.339%2C0.017
%3B0.172%2C0.565%2C0.017%3B0.145%2C0.522%2C0.017""".replace("\n", "")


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
    query = urllib.parse.parse_qs(QUERY_SAMPLE_2)
    refs = decode_circles(query["refs"][0])
    preds = decode_circles(query["preds"][0])
    all_circles = np.vstack((refs, preds))

    min_corner = (all_circles[:, :2] - all_circles[:, 2:]).min(axis=0) - PADDING
    max_corner = (all_circles[:, :2] + all_circles[:, 2:]).max(axis=0) + PADDING
    width, height = np.ceil((max_corner - min_corner) * OUTPUT_SCALE).astype(int)

    # Scene coordinates of each pixel center; the same step on both axes keeps circles round.
    x_coordinates = min_corner[0] + (np.arange(width) + 0.5) / OUTPUT_SCALE
    y_coordinates = (min_corner[1] + (np.arange(height) + 0.5) / OUTPUT_SCALE)[:, None]

    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., 3] = ALPHA
    image[circle_mask(preds, x_coordinates, y_coordinates), 0] = 255  # red
    image[circle_mask(refs, x_coordinates, y_coordinates), 2] = 255  # blue

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
