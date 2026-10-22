"""Animate the shift scene: predictions slide right 1 pixel per frame from a non-overlapping start.

The image scene starts one full image width to the left and goes to assets/image_shift.

Run from the repo root: uv run example/utility/scripts/render_frames.py
"""

from pathlib import Path

from PIL import Image

from utility.samples import encode_masks
from utility.sequence import ASSETS_DIR, ShiftScene

FRAME_DURATION_MS = 30
FINAL_HOLD_MS = 1500  # keep the original layout on screen before the GIF loops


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
        pixels = encode_masks(scene.prediction_mask(offset), scene.ground_truth_mask)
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


if __name__ == "__main__":
    main()
