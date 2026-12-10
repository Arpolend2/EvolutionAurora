import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from animation_drawing import SUPERSAMPLE, stroke, through


# Pose of the static card (frame 0): ankle bends, four toe tips, webbing creases.
STATIC_POSE = (
    (120.75, 41.5), (134.5, 38.5), (93.75, 63.75), (117.25, 87),
    (146.5, 85.5), (164.75, 65.5), (125.5, 47.75), (136.75, 55),
)

# Frames 1-15, traced in order. They are re-centred on the static pose so the
# cycle flows out of and back into the card artwork.
TRACED_POSES = (
    ((122, 44), (135, 47), (91, 70), (108, 89), (137, 89), (156, 75), (125, 58), (132, 59)),
    ((116, 43), (128, 41), (93, 77), (120, 85), (142, 72), (147, 69), (121, 53), None),
    ((113, 42), (125, 44), (94, 60), (114, 81), (139, 83), (143, 74), (119, 51), (128, 56)),
    ((126, 39), (137, 46), (105, 62), (127, 82), (152, 81), (162, 75), (132, 51), (138, 55)),
    ((126, 42), (138, 47), (98, 71), (118, 83), (142, 82), (158, 72), (128, 56), (136, 58)),
    ((124, 36), (135, 43), (98, 54), (116, 78), (139, 80), (150, 79), (125, 49), None),
    ((120, 45), (131, 45), (94, 76), (114, 89), (139, 87), (155, 73), (122, 58), (132, 59)),
    ((124, 37), (134, 49), (103, 55), (121, 83), (141, 84), (145, 88), (127, 55), None),
    ((120, 42), (133, 42), (98, 66), (118, 84), (142, 83), (157, 68), (123, 53), (133, 54)),
    ((118, 37), (129, 43), (92, 67), (110, 86), (136, 86), (143, 84), (121, 52), None),
    ((126, 39), (136, 47), (94, 62), (107, 78), (131, 82), (146, 77), (124, 53), (132, 56)),
    ((122, 36), (133, 40), (93, 53), (112, 77), (137, 74), (145, 72), (123, 45), None),
    ((125, 40), (137, 42), (94, 64), (115, 77), (139, 77), (155, 66), (127, 49), (134, 51)),
    ((125, 34), (137, 38), (103, 52), (116, 75), (139, 79), (151, 74), (128, 44), (135, 47)),
    ((122, 43), (133, 43), (95, 72), (115, 88), (139, 85), (156, 73), (124, 55), (133, 57)),
)

# Water rings traced from the static card (points lie on the curves). Each
# frame shows a part of every ring, so the rings open and close in place.
WATER_POINTS = (
    ((87, 61.25), (85, 67.5), (86.5, 73.5), (92, 79),
     (99.5, 83), (105.5, 85.5)),
    ((170.25, 62.5), (173, 69), (171.5, 76.75), (167, 81.5),
     (159.25, 87), (149, 91.5), (140.5, 93.5), (127.5, 95.25)),
    ((77.5, 64.5), (73.5, 71.5), (74.25, 76.75), (78.5, 82),
     (86.25, 87), (97.25, 90.5), (106, 91.5)),
    ((179, 81), (175, 88.25), (168.25, 94), (155, 100),
     (140.25, 103), (125, 103), (111.25, 101), (97, 96.25),
     (97, 94.5)),
)
WATER_STARTS = (
    (0.12, 0.06, 0.08, 0.25), (0.05, 0.35, 0.03, 0.00), (0.23, 0.13, 0.22, 0.09),
    (0.07, 0.32, 0.05, 0.08), (0.06, 0.24, 0.04, 0.10), (0.18, 0.08, 0.17, 0.25),
    (0.11, 0.13, 0.09, 0.26), (0.03, 0.43, 0.00, 0.39), (0.11, 0.08, 0.11, 0.12),
    (0.10, 0.13, 0.09, 0.24), (0.05, 0.13, 0.07, 0.05), (0.15, 0.13, 0.17, 0.23),
    (0.05, 0.06, 0.07, 0.10), (0.11, 0.16, 0.14, 0.18), (0.16, 0.12, 0.11, 0.27),
)
WATER_ENDS = (
    (0.73, 0.95, 0.95, 0.95), (0.65, 0.72, 0.92, 0.91), (0.90, 0.83, 0.77, 0.92),
    (0.94, 0.68, 0.72, 0.99), (0.81, 0.94, 0.95, 0.94), (0.67, 0.91, 0.99, 0.89),
    (0.78, 0.93, 0.86, 0.91), (0.77, 0.75, 0.99, 0.95), (0.74, 0.96, 0.96, 0.94),
    (0.69, 0.82, 0.99, 0.95), (0.88, 0.98, 0.90, 0.98), (0.67, 0.91, 0.99, 0.89),
    (0.77, 0.97, 0.99, 0.98), (0.77, 0.86, 0.94, 0.97), (0.77, 0.91, 0.90, 0.95),
)

SWAY = 5.5
# The leg swings from the body above the card, so its top moves too.
PIVOT_Y = -40
STYLE = {"line": 1.275, "soft": 0.22, "halo_blur": 3.95, "halo": 0.4,
         "halo_color": (11, 255, 39), "core_color": (238, 255, 246)}


def pose(frame):
    if frame == 0:
        return STATIC_POSE
    # Frame 0 sits between traced frames 15 and 1, so shift every traced pose
    # by the offset between the static pose and that neighbourhood.
    traced = [np.array([point if point is not None else (np.nan, np.nan) for point in p],
                       dtype=float) for p in TRACED_POSES]
    neighbours = np.nanmean((traced[0], traced[-1]), axis=0)
    shifted = traced[frame - 1] + (np.array(STATIC_POSE, dtype=float) - neighbours)
    shifted[:, 0] += sway_offset(frame, shifted[:, 1])
    return tuple(None if np.isnan(point[0]) else tuple(point) for point in shifted)


def sway_offset(frame, y):
    # Side-to-side sway around the fixed top of the leg; zero on frame 0.
    sway = SWAY * np.sin(2 * np.pi * frame / 16)
    return sway * (np.asarray(y, dtype=float) - PIVOT_Y) / (85 - PIVOT_Y)


def water_span(frame, ring):
    if frame == 0:
        return 0.0, 1.0
    starts = [values[ring] for values in WATER_STARTS]
    ends = [values[ring] for values in WATER_ENDS]
    start = starts[frame - 1] - (starts[0] + starts[-1]) / 2
    end = ends[frame - 1] + 1 - (ends[0] + ends[-1]) / 2
    return max(0.0, start), min(1.0, end)


def draw_swimming_frame(size, frame, style=None):
    style = {**STYLE, **(style or {})}
    line = style["line"]
    left_bend, right_bend, left, inner_left, inner_right, right, vein_left, vein_right = (
        pose(frame))
    mask_size = tuple(dimension * SUPERSAMPLE for dimension in size)
    foot = Image.new("L", mask_size)
    draw = ImageDraw.Draw(foot)

    def line_stroke(controls, widths, span=(0, 1)):
        stroke(draw, np.asarray(controls, dtype=float),
               tuple(width * line for width in widths), span)

    for start, anchor, bend, tip, side, rest in (
            ((130, 6.5), (127, 21), left_bend, left, -1, STATIC_POSE[0]),
            ((138.5, 5.5), (136.5, 21), right_bend, right, 1, STATIC_POSE[1])):
        upper = np.array((start, (start[0] - 0.4, 10), (anchor[0] + 0.9, 17),
                          (anchor[0] - 0.5, 24)), dtype=float)
        # Lean the shin towards the ankle so the leg bends without a kink.
        lean = bend[0] - rest[0] - sway_offset(frame, bend[1])
        lean_at = lambda y: (sway_offset(frame, y)
                             + lean * np.clip((np.asarray(y) - 6) / (bend[1] - 6), 0, 1))
        upper[:, 0] += lean_at(upper[:, 1])
        anchor = (anchor[0] + lean_at(anchor[1]), anchor[1])
        line_stroke(upper, (0.85, 2.2, 2.85, 3.05))
        ax, ay = anchor
        x, y = bend
        tx, ty = tip
        turn = (tx - x) * 0.15 if side < 0 else -0.7
        handle_y = y - (5 if side < 0 else 7)
        lead = x - turn + lean_at(handle_y) - lean_at(y)
        lead = min(lead, ax + 1.2) if side < 0 else lead
        line_stroke((anchor, (ax - 0.7 + lean_at(ay + 5) - lean_at(ay), ay + 5),
                     (lead, handle_y), bend,
                     (2 * x - lead, 2 * y - handle_y), (tx - (tx - x) * 0.36, ty - 5), tip),
                    (2.9, 3.25, 3.2, 2.6, 0.9))
    for outer, inner in ((left, inner_left), (right, inner_right)):
        dx, dy = inner[0] - outer[0], inner[1] - outer[1]
        line_stroke((outer, (outer[0] + dx * 0.53, outer[1] - 1),
                     (inner[0] - dx * 0.11, inner[1] - dy * 0.62), inner),
                    (0.55, 2.1, 2.6, 1.5))
    dx = inner_right[0] - inner_left[0]
    arch = min(10, dx * 0.42)
    line_stroke((inner_left, (inner_left[0] + dx * 0.25, inner_left[1] - arch),
                 (inner_right[0] - dx * 0.23, inner_right[1] - arch), inner_right),
                (1.6, 2.75, 2.8, 1.6))
    for start, tip in ((vein_left, inner_left), (vein_right, inner_right)):
        if start is not None:
            dx, dy = tip[0] - start[0], tip[1] - start[1]
            line_stroke((start, (start[0] + dx * 0.27, start[1] + dy * 0.26),
                         (tip[0] - dx * 0.24, tip[1] - dy * 0.4), tip),
                        (0.25, 1.85, 2.9, 3.35, 1.65))

    water = Image.new("L", mask_size)
    draw = ImageDraw.Draw(water)
    for ring, points in enumerate(WATER_POINTS):
        line_stroke(through(points), (0.1, 2.1, 2.7, 2.35, 1.7, 0.05), water_span(frame, ring))
    water.paste(0, mask=foot.filter(ImageFilter.MaxFilter(11)))
    water.paste(255, mask=foot)
    mask = water.filter(ImageFilter.GaussianBlur(style["soft"] * SUPERSAMPLE))
    ink = mask.resize(size, Image.Resampling.LANCZOS)
    halo = ink.filter(ImageFilter.GaussianBlur(style["halo_blur"]))
    art = Image.new("RGBA", size, style["halo_color"])
    art.putalpha(halo.point(lambda value: min(255, round(value * style["halo"]))))
    core = Image.new("RGBA", size, style["core_color"])
    core.putalpha(ink)
    art.alpha_composite(core)
    return art

