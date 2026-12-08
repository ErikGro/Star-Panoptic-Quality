"""Animate one metaball run, each frame above the event timeline, for the README and notebook.

Writes assets/split_merge/split_merge_metaballs.gif.

Run from the repo root: uv run example/utility/scripts/render_split_merge_gif.py
"""

from io import BytesIO
from pathlib import Path

from PIL import Image

from utility.longitudinal import FIGURE_DPI, draw_image, draw_timeline, figure_png, simulate_run
from utility.metaball_simulation import simulate_metaballs

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "split_merge" / "split_merge_metaballs.gif"
)
SEED = 0
WIDTH_PX = 480
# The scenes are flat fills on white, so 64 colors keep the edges clean at a third of the size.
NUM_COLORS = 64
FRAME_DURATION_MS = 100
FINAL_HOLD_MS = 1500  # keep the last frame on screen before the GIF loops


def png_image(png: bytes) -> Image.Image:
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGB")


def main() -> None:
    run = simulate_run(simulate_metaballs, SEED, splits=True, merges=True)
    figure_width = WIDTH_PX / FIGURE_DPI
    stacked_frames: list[Image.Image] = []
    for frame in range(len(run.lineage.track_maps)):
        image = png_image(figure_png(draw_image(run, frame, figure_width)))
        timeline = png_image(figure_png(draw_timeline(run.lineage, frame, figure_width)))
        stacked = Image.new("RGB", (image.width, image.height + timeline.height), "white")
        stacked.paste(image, (0, 0))
        stacked.paste(timeline, (0, image.height))
        stacked_frames.append(stacked)

    # One palette for all frames, from a sample of them, so unchanged pixels keep their index
    # and the GIF stores only what changes between frames.
    sample = stacked_frames[:: max(len(stacked_frames) // 8, 1)]
    sheet = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
    for index, stacked in enumerate(sample):
        sheet.paste(stacked, (0, index * stacked.height))
    palette = sheet.quantize(colors=NUM_COLORS, method=Image.Quantize.MEDIANCUT)
    frames = [
        stacked.quantize(palette=palette, dither=Image.Dither.NONE) for stacked in stacked_frames
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    durations = [FRAME_DURATION_MS] * (len(frames) - 1) + [FINAL_HOLD_MS]
    frames[0].save(
        OUTPUT_PATH,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main()
