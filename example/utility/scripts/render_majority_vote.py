"""Write the majority vote of the expert annotations as an image: every instance opaque in its
own color on a transparent background.

Run from the repo root: uv run example/utility/scripts/render_majority_vote.py
"""

from PIL import Image

from utility.expert_disagreement import MAJORITY_VOTE_IMAGE, ExpertScene, render_instances


def main() -> None:
    scene = ExpertScene.from_images()
    Image.fromarray(render_instances(scene.ground_truth.labels)).save(MAJORITY_VOTE_IMAGE)
    print(MAJORITY_VOTE_IMAGE)


if __name__ == "__main__":
    main()
