import urllib.parse

import numpy as np
from PIL import Image

# 1. Parse the input string
input_str = """refs=0.225%2C0.503%2C0.04%3B0.533%2C0.583%2C0.117%3B0.776%2C0.586
%2C0.111%3B0.312%2C0.63%2C0.071&preds=0.279%2C0.581%2C0.118%3B0.512%2C0.583
%2C0.108%3B0.731%2C0.497%2C0.037%3B0.762%2C0.66%2C0.06%3B0.821%2C0.51%2C0.041"""

parsed = urllib.parse.parse_qs(input_str)


def parse_circles(circle_str):
    return [tuple(map(float, c.split(","))) for c in circle_str.split(";")]


refs = parse_circles(parsed["refs"][0])
preds = parse_circles(parsed["preds"][0])
all_circles = refs + preds

# 2. Calculate the global bounding box (min/max bounds of all circles)
min_x = min(x - r for x, y, r in all_circles)
max_x = max(x + r for x, y, r in all_circles)
min_y = min(y - r for x, y, r in all_circles)
max_y = max(y + r for x, y, r in all_circles)

# Add a small padding margin (2% of the normalized space) so edges don't touch the exact border
padding = 0.02
min_x -= padding
max_x += padding
min_y -= padding
max_y += padding

# 3. Determine new dynamic resolution (maintaining the 512 base scale density)
BASE_RESOLUTION = 512
width = int((max_x - min_x) * BASE_RESOLUTION)
height = int((max_y - min_y) * BASE_RESOLUTION)

# Create an empty RGBA image of the tightly cropped size
image_data = np.zeros((height, width, 4), dtype=np.uint8)
image_data[:, :, 3] = int(255 * 0.7)  # Alpha to 0.7

# Create fast 1D arrays matching the exact shifted coordinate window for broadcasting
x_norm = np.linspace(min_x, max_x, width).reshape(1, width)
y_norm = np.linspace(min_y, max_y, height).reshape(height, 1)


# 4. Draw the circles
def draw_circles(img_data, circles, channel):
    for x, y, r in circles:
        # Broadcasting automatically expands the 1D arrays into a 2D distance grid
        dist_sq = (x_norm - x) ** 2 + (y_norm - y) ** 2
        mask = dist_sq <= r**2
        img_data[mask, channel] = 255


# Draw refs to the Blue channel (index 2)
draw_circles(image_data, refs, channel=2)

# Draw preds to the Red channel (index 0)
draw_circles(image_data, preds, channel=0)

# 5. Save and display
img = Image.fromarray(image_data, "RGBA")
img.save("./assets/sample_1.png")
