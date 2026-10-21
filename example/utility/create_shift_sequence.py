"""Animate the shift scenes: predictions slide down 1 pixel per frame from a non-overlapping start.

The image scene starts one full image height up and goes to assets/image_shift. The circle scene
of QUERY_SAMPLE_2 goes to assets/sample_2_shift.

Run from example/: python -m utility.create_shift_sequence
"""

from pathlib import Path

import numpy as np
from PIL import Image

from StarPQ import SegmentMask

from .create_assets import ALPHA, QUERY_SAMPLE_2
from .shift_sequence import ASSETS_DIR, ShiftScene

FRAME_DURATION_MS = 30
FINAL_HOLD_MS = 1500  # keep the original layout on screen before the GIF loops


def render_frame(ground_truth: SegmentMask, prediction: SegmentMask) -> np.ndarray:
    """RGBA image in the style of create_assets: red preds, blue refs, uniform alpha."""

    image = np.zeros((*ground_truth.shape, 4), dtype=np.uint8)
    image[..., 3] = ALPHA
    image[prediction, 0] = 255  # red
    image[ground_truth, 2] = 255  # blue
    return image


def write_sequence(scene: ShiftScene, output_dir: Path) -> None:
    """PNG frames from `max_offset` down to offset 0, and a GIF named after `output_dir`."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in output_dir.glob("frame_*.png"):
        stale_frame.unlink()

    # GIF has no partial alpha, so its frames are flattened onto white.
    height, width = scene.ground_truth_mask.shape
    white = Image.new("RGBA", (width, height), "white")
    gif_frames = []
    for index, offset in enumerate(range(scene.max_offset, -1, -1)):
        pixels = render_frame(scene.ground_truth_mask, scene.prediction_mask(offset))
        frame = Image.fromarray(pixels)
        frame.save(output_dir / f"frame_{index:03d}.png")
        gif_frames.append(Image.alpha_composite(white, frame).convert("RGB"))

    durations = [FRAME_DURATION_MS] * (len(gif_frames) - 1) + [FINAL_HOLD_MS]
    gif_frames[0].save(
        output_dir / f"{output_dir.name}.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
    )


def main() -> None:
    write_sequence(ShiftScene.from_images(), ASSETS_DIR / "image_shift")
    write_sequence(ShiftScene.from_query(QUERY_SAMPLE_2), ASSETS_DIR / "sample_2_shift")


if __name__ == "__main__":
    main()
