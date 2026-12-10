from math import sin, tau

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from cooperation_artwork import warp
from stabilized_artwork import select_components, smoothstep


# (joint, toes, alternating gait phase, outline of the leg on the card)
LEGS = (
    ((119, 26), (104, 28), 0, ((95, 19), (120, 19), (120, 25), (111, 28), (105, 34), (95, 34))),
    ((85, 57), (72, 55), 2, ((63, 42), (83, 42), (91, 52), (84, 61), (77, 65), (63, 65))),
    ((138, 35), (148, 54), 2, ((130, 35), (144, 33), (156, 46), (157, 61), (128, 61), (128, 47))),
    ((101, 65), (105, 82), 0, ((101, 61), (115, 61), (119, 78), (117, 90), (92, 90), (96, 72))),
)
BODY_X = np.array((0, 5, 10, 15, 20, 25, 30, 36, 43, 52, 64, 80, 100, 124, 153, 181, 212, 243, 274))
BODY_TRACK = np.column_stack((BODY_X, np.rint(-0.86 * BODY_X))).astype(int)


def foot_offset(frame, phase):
    """Displacement from the initial toe positions, in card coordinates."""
    landings = (0, *range(phase or 4, len(BODY_TRACK), 4))
    for start, end in zip(landings, landings[1:]):
        if frame >= end:
            continue
        push = start + (end - start > 2)
        plant = BODY_TRACK[start]
        if frame <= push:
            return plant
        t = (frame - push) / (end - push)
        return (plant + (BODY_TRACK[end] - plant) * smoothstep(t)
                + (0, -6 * sin(tau * t / 2)))
    raise ValueError(f"No foot position for frame {frame}")


def leg_art(art, joint, toes, travel):
    columns, rows = art.size
    y, x = np.indices((rows, columns), dtype=float)
    span = toes + travel - joint
    projection = ((x - joint[0]) * span[0] + (y - joint[1]) * span[1]) / (span @ span)
    weight = smoothstep((projection - 0.10) / 0.66)
    return warp(np.asarray(art), weight * travel[0], weight * travel[1])


def tail_loss_frames(reference, count):
    tail, lizard = select_components(
        reference, lambda x0, y0, x1, y1, size: x0 >= 115 and y0 >= 70)
    body = lizard.copy()
    legs = []
    for joint, toes, phase, polygon in LEGS:
        region = Image.new("L", reference.size)
        ImageDraw.Draw(region).polygon(polygon, fill=255)
        body.paste((0, 0, 0, 0), (0, 0, *body.size), region)
        leg = Image.composite(lizard, Image.new("RGBA", reference.size),
                              region.filter(ImageFilter.MaxFilter(3)))
        x0, y0, x1, y1 = leg.getbbox()
        origin = np.maximum(0, (x0 - 20, y0 - 20))
        leg = leg.crop((*origin, min(leg.width, x1 + 20), min(leg.height, y1 + 20)))
        legs.append((leg, origin, np.array(joint) - origin, np.array(toes) - origin, phase))

    tail_pixels = np.asarray(tail)
    flex = np.broadcast_to(smoothstep((np.arange(tail.width) - 136) / 45),
                           tail_pixels.shape[:2])
    rows, columns = np.indices(tail_pixels.shape[:2], dtype=float)
    body_pixels = np.asarray(body).astype(float)
    yield reference
    for frame in range(1, count):
        wave = sin(tau * frame / 8)
        bend = flex * (5 * wave)
        moving_tail = np.asarray(warp(tail_pixels, np.zeros_like(flex), bend))
        result = Image.fromarray(np.where((flex > 0)[:, :, None], moving_tail, tail_pixels))
        displacement = BODY_TRACK[frame]
        if displacement[1] > -110:
            # The stump straightens and then curls through the bottom to the left as the lizard crawls off,
            # away from the dropped tail, and keeps writhing.
            straighten = smoothstep(frame / 3)
            curl = smoothstep((frame - 3) / 4) * (2.6 + 0.25 * wave)
            result.alpha_composite(Image.fromarray(curled_stump(body_pixels, rows, columns,
                                                                straighten, curl)),
                                   tuple(displacement))
            for leg, origin, joint, toes, phase in legs:
                travel = foot_offset(frame, phase) - displacement
                result.alpha_composite(leg_art(leg, joint, toes, travel), tuple(origin + displacement))
        yield result


# Midline of the stump ribbon (between the back and belly strokes) from the hip to the cut end.
STUMP_MIDLINE = ((84, 66), (81, 72), (77.5, 76), (76, 80), (75.5, 85), (76, 90), (79, 94),
                 (85, 98.5), (96, 100.5), (106, 99), (113.5, 97.5))
HALF_WIDTH = 9.5


def stump_centerline(alpha=None):
    """Arc-length samples of the stump's midline from its root to its cut end."""
    control = np.array(STUMP_MIDLINE, dtype=float)
    lengths = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(control, axis=0).T))))
    dense = np.arange(0, lengths[-1], 0.25)
    points = np.column_stack((np.interp(dense, lengths, control[:, 0]),
                              np.interp(dense, lengths, control[:, 1])))
    kernel = np.ones(17) / 17
    points = np.column_stack([np.convolve(np.pad(points[:, i], 8, mode="edge"), kernel, "valid")
                              for i in (0, 1)])
    lengths = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))
    s = np.arange(0, lengths[-1], 0.25)
    points = np.column_stack((np.interp(s, lengths, points[:, 0]), np.interp(s, lengths, points[:, 1])))
    step = np.gradient(points, axis=0)
    return s, points, np.unwrap(np.arctan2(step[:, 1], step[:, 0]))

def along_line(x, y, points, angles, s):
    """Arc length, tangential overshoot and normal offset of pixels to a centre line."""
    distance = np.hypot(x[..., None] - points[:, 0], y[..., None] - points[:, 1])
    nearest = distance.argmin(-1)
    dx, dy = x - points[nearest, 0], y - points[nearest, 1]
    cos, sin_ = np.cos(angles[nearest]), np.sin(angles[nearest])
    along, normal = dx * cos + dy * sin_, -dx * sin_ + dy * cos
    position = s[nearest]
    inside = ((np.abs(normal) <= HALF_WIDTH) & ((position > 0) | (along >= 0))
              & ((position < s[-1]) | (along <= HALF_WIDTH)))
    return nearest, along, normal, inside


def curled_stump(pixels, rows, columns, straighten, curl):
    """Bend the stump about its root while keeping its length."""
    s, points, angles = stump_centerline()
    # The stump fully straightens along the body, then curls clockwise through the bottom to the left.
    bent_angles = angles + straighten * (angles[0] - angles) + curl * s / s[-1]
    step = np.column_stack((np.cos(bent_angles), np.sin(bent_angles))) * 0.25
    bent = points[0] + np.concatenate(([[0, 0]], np.cumsum(step[:-1], axis=0)))

    _, _, _, original = along_line(columns, rows, points, angles, s)
    nearest, along, normal, inside = along_line(columns, rows, bent, bent_angles, s)
    cos, sin_ = np.cos(angles[nearest]), np.sin(angles[nearest])
    sx = points[nearest, 0] + along * cos - normal * sin_
    sy = points[nearest, 1] + along * sin_ + normal * cos

    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = (sx - x0)[:, :, None], (sy - y0)[:, :, None]
    height, width = pixels.shape[:2]
    premultiplied = pixels.copy()
    premultiplied[:, :, :3] *= pixels[:, :, 3:] / 255
    # Only the stump's own strokes are carried along the bent line.
    source = np.where(original[:, :, None], premultiplied, 0)

    def at(x, y):
        return source[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]

    moved = ((at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy)
             + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy)
    result = np.where(inside[:, :, None], moved, np.where(original[:, :, None], 0, premultiplied))
    alpha = result[:, :, 3:]
    result[:, :, :3] = np.where(alpha > 0, result[:, :, :3] * 255 / np.maximum(alpha, 1e-6), 0)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)