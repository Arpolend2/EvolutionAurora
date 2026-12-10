import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from animation_drawing import SUPERSAMPLE, stroke, through


# Front near/far, rear far/near. Each entry is a traced centerline and its widths.
LEGS = (
    (((92, 74), (94, 82), (96.5, 89), (103.5, 97), (107, 105),
      (104.5, 117), (100.5, 128), (98.5, 136), (94, 139.75)),
     (4.8, 4.7, 5.2, 5.6, 4.3, 3.5, 3.6, 4.7, 0.8)),
    (((121.5, 100), (118, 106), (116.3, 114), (118, 121), (120, 130),
      (118.5, 135), (115.5, 139.5)),
     (0.25, 2.1, 3.8, 3.5, 3.7, 2.7, 0.3)),
    (((133, 108.5), (137.5, 113.5), (143, 122), (146.5, 131),
      (144, 136), (138, 140)),
     (0.25, 1.8, 3.7, 5.4, 5, 0.45)),
    (((165.5, 101), (160.5, 106), (158.6, 113), (161.5, 123),
      (165.5, 132), (163.5, 138), (158.5, 141)),
     (0.25, 2.8, 4, 4.8, 5.4, 4.5, 0.45)),
)

# Body travel and each foot's (horizontal displacement, lift) in card space.
STEPS = (
    (0, ((0, 0), (0, 0), (0, 0), (0, 0))),
    (-1, ((0, 0), (-2, 5), (0, 0), (-2, 5))),
    (-3, ((0, 0), (-8, 10), (0, 0), (-7, 9))),
    (-6, ((-1, 3), (-15, 6), (-2, 4), (-13, 5))),
    (-9, ((-4, 8), (-18, 0), (-6, 8), (-17, 0))),
    (-12, ((-10, 14), (-18, 0), (-12, 11), (-17, 0))),
    (-15, ((-16, 11), (-18, 0), (-17, 6), (-17, 0))),
    (-18, ((-20, 6), (-18, 0), (-20, 0), (-17, 0))),
)
STRIDE = 19
CONTACT_FRAME = 8


def _walk():
    # Two identical strides: the dinosaur keeps walking forward instead of
    # stepping back, and each stride ends in the card pose.
    steps = []
    for stride in range(2):
        for frame, (body_x, feet) in enumerate(STEPS):
            share = frame / len(STEPS)
            body = -STRIDE * (stride + share)
            feet = tuple((foot_x - body_x + body, lift) for foot_x, lift in feet)
            steps.append((body, feet))
    return tuple(steps)


WALK = _walk()


def glowing_ink(mask, size, core_color):
    core = mask.resize(size, Image.Resampling.LANCZOS)
    halo = core.filter(ImageFilter.GaussianBlur(2.4))
    art = Image.new("RGBA", size, (16, 255, 51))
    art.putalpha(halo.point(lambda value: round(value * 0.55)))
    light = Image.new("RGBA", size, core_color)
    light.putalpha(core)
    art.alpha_composite(light)
    return art


def turtle_art(size, mask_size):
    mask = Image.new("L", mask_size)
    draw = ImageDraw.Draw(mask)
    for points, widths in (
            (((69, 137.2), (71.5, 132), (75.5, 130.4), (79.5, 132.7),
              (82, 137.4), (75.5, 138.3), (69, 137.2)), (1.3, 1.65, 1.3)),
            (((70.3, 135.4), (67.6, 133.4), (64.5, 134.2),
              (64.1, 136.1), (66.1, 137.3), (69, 137.2)), (0.9, 1.3, 0.9)),
            (((73, 132), (76, 134.6), (75.5, 137.6)), (0.55, 1, 0.55)),
            (((71.7, 138), (71, 139.6), (69.5, 140)), (1.35, 1.5, 0.7)),
            (((79.2, 138), (80.4, 140), (78.5, 140.4)), (1.35, 1.5, 0.7)),
            (((81.6, 137.3), (83.2, 137.35), (84.4, 136.4)), (1.05, 0.95, 0.3))):
        stroke(draw, through(points), widths)
    x, y = 65.5 * SUPERSAMPLE, 135.1 * SUPERSAMPLE
    radius = 0.45 * SUPERSAMPLE
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return glowing_ink(mask, size, (228, 255, 236))


def large_frames(reference):
    size = reference.size
    mask_size = tuple(dimension * SUPERSAMPLE for dimension in size)
    # The first stroke overlaps the chest on the same centerline before the bend.
    join = Image.new("L", size)
    ImageDraw.Draw(join).polygon(
        ((0, 83), (112, 83), (114, 95), (178, 96), (178, 145), (0, 145)), fill=255)
    join = join.filter(ImageFilter.GaussianBlur(2))
    turtle = turtle_art(size, mask_size)

    for frame, (body_x, feet) in enumerate(WALK):
        if frame in (0, len(STEPS)):
            yield reference
            continue

        mask = Image.new("L", mask_size)
        draw = ImageDraw.Draw(mask)
        for (rest, widths), (foot_x, lift) in zip(LEGS, feet):
            points = np.array(rest, dtype=float)
            travel = np.linspace(0, 1, len(points)) ** 2
            points[:, 0] += (foot_x - body_x) * travel
            points[:, 1] -= lift * travel
            stroke(draw, through(points), widths)
        legs = glowing_ink(mask, size, (214, 255, 228))
        pose = Image.composite(legs, reference, join)
        # Dinosaur frame of reference: the body stays put and the turtle drifts back.
        result = Image.new("RGBA", size)
        if frame < CONTACT_FRAME:
            result.alpha_composite(turtle, (-round(body_x), 0))
        result.alpha_composite(pose)
        yield result
