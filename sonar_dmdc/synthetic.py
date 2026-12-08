"""Procedural sonar-colored shape scenes for execution exercises only."""
import numpy as np
from PIL import Image, ImageDraw

CLASSES = ['background', 'aircraft', 'ship', 'car', 'human_body', 'mine']


def make_scene(seed, size=64):
    if size < 32:
        raise ValueError('size must be >=32')
    rng = np.random.default_rng(seed)
    mask = Image.new('L', (size, size))
    draw = ImageDraw.Draw(mask)
    for label in range(1, 6):
        x, y = rng.uniform(.1, .8, 2)*size
        w, h = rng.uniform(.08, .18, 2)*size
        if label == 1:
            draw.rectangle((x, y+h*.35, x+w, y+h*.65), fill=label)
            draw.rectangle((x+w*.4, y, x+w*.6, y+h), fill=label)
        elif label == 3:
            draw.rectangle((x, y, x+w, y+h), fill=label)
        elif label == 4:
            draw.ellipse((x, y, x+w*.4, y+h*.4), fill=label)
            draw.rectangle((x, y+h*.3, x+w*.8, y+h), fill=label)
        else:
            draw.ellipse((x, y, x+w, y+h), fill=label)
    target = np.asarray(mask).copy()
    intensity = rng.gamma(2., 10., (size, size)) + (target > 0)*rng.uniform(70, 160, (size, size))
    image = np.stack((intensity*1.2, intensity*.85, intensity*.35), -1).clip(0, 255).astype(np.uint8)
    return image, target
