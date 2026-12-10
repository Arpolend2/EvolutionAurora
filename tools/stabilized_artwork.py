from math import cos, sin, tau

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from cooperation_artwork import components, warp
from large_artwork import glowing_ink


INK = (232, 255, 240)
HALO = (16, 255, 51)


def coverage(art):
    """Stroke coverage of a lit image; its halo is discarded."""
    pixels = np.asarray(art, dtype=np.float32)
    alpha = pixels[:, :, 3] / 255
    return np.clip(alpha * (pixels[:, :, 0] - HALO[0]) / (INK[0] - HALO[0]), 0, 1)


def light(core, colors=None):
    """Light the whole scene at once, matching the glow of the card drawings."""
    blurred = Image.fromarray(np.rint(core * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6))
    halo = np.clip(0.43 * np.asarray(blurred, dtype=np.float32) / 255, 0, 1) * (1 - core)
    alpha = core + halo
    ink = np.broadcast_to(np.array(INK, dtype=np.float32), core.shape + (3,)) if colors is None else colors
    rgb = (ink * core[:, :, None] + np.array(HALO, dtype=np.float32) * halo[:, :, None]) \
        / np.maximum(alpha, 1e-6)[:, :, None]
    return Image.fromarray(np.dstack((np.clip(np.rint(rgb), 0, 255),
                                      np.rint(alpha * 255))).astype(np.uint8))


def relight(art):
    return light(coverage(art))


def translate(art, offset):
    result = Image.new("RGBA", art.size)
    result.alpha_composite(art, tuple(offset))
    return result


def anchor_shift(target, source, box, radius):
    """Match the selected landmark, not the changing silhouette of the whole frame."""
    x0, y0, x1, y1 = box
    template = target[y0:y1, x0:x1]
    template_sum = template.sum()
    padded = np.pad(source, radius)
    best = (-float("inf"), 0, 0)
    for dy in range(-radius, radius + 1):
        y = y0 + radius - dy
        for dx in range(-radius, radius + 1):
            x = x0 + radius - dx
            sample = padded[y:y + y1 - y0, x:x + x1 - x0]
            overlap = np.minimum(template, sample).sum()
            score = 2 * overlap / max(1, template_sum + sample.sum())
            score -= 0.0005 * (dx * dx + dy * dy)
            best = max(best, (score, dx, dy))
    return np.array(best[1:])


def mask(art):
    return np.asarray(art.getchannel("A"), dtype=np.float32) / 255


def select_components(art, select, threshold=110):
    pixels = np.asarray(art)
    labels, boxes = components(pixels[:, :, 3], threshold)
    chosen = np.isin(labels, [i for i, box in enumerate(boxes[1:], 1) if select(*box)])
    return (Image.fromarray(np.where(keep[:, :, None], pixels, 0))
            for keep in (chosen, ~chosen))


def restyle(art):
    core = np.clip((mask(art) - 60 / 255) * (255 * 255 / 140), 0, 255).astype(np.uint8)
    return glowing_ink(Image.fromarray(core), art.size, INK)


def core_bounds(alpha, box=None):
    x, y, x1, y1 = box or (0, 0, alpha.shape[1], alpha.shape[0])
    ys, xs = np.where(alpha[y:y1, x:x1] > 0.43)
    return np.array((x + xs.min(), y + ys.min(), x + xs.max(), y + ys.max()))


def symbiosis_frames(reference, count):
    small, large = select_components(reference, lambda x0, y0, x1, y1, size: y0 >= 77)
    fish = []
    # The camera follows both fish swimming right: only their tails beat,
    # each fish anchored at its snout.
    for art, tail_end, span, amplitude, lag in ((large, 86, 30, 3.5, 0), (small, 118, 22, 3, 1.3)):
        pixels = np.asarray(art)
        flex = np.broadcast_to(smoothstep((tail_end - np.arange(art.width)) / span) ** 1.5,
                               pixels.shape[:2])
        fish.append((pixels, flex, amplitude, lag))
    yield reference
    for frame in range(1, count):
        phase = tau * frame / count
        # They drift apart vertically and come back together.
        apart = (1 - cos(phase)) / 2
        result = Image.new("RGBA", reference.size)
        for (pixels, flex, amplitude, lag), shift in zip(fish, (-5 * apart, 12 * apart)):
            beat = amplitude * sin(2 * phase - lag)
            bent = warp(pixels, np.zeros_like(flex), flex * beat + shift)
            result.alpha_composite(bent if isinstance(bent, Image.Image) else Image.fromarray(bent))
        yield result


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def communication_frames(reference, count):
    pixels = np.asarray(reference)
    y, x = np.indices(pixels.shape[:2], dtype=float)
    head = (1 - smoothstep((y - 43) / 10)) * smoothstep((44 - abs(x - 125)) / 9)
    antennae = (1 - smoothstep((y - 10) / 25)) * smoothstep((42 - abs(x - 125)) / 9)
    ants = tuple(np.where(side[:, :, None], pixels, 0) for side in (x < 125, x >= 125))
    yield reference
    for frame in range(1, count):
        phase = tau * frame / count
        pose = Image.new("RGBA", reference.size)
        for ant, direction, pivot_x in zip(ants, (1, -1), (86, 162)):
            tilt = direction * head * (0.10 * sin(phase))
            dx = -(y - 43) * tilt + antennae * direction * (3 * sin(phase) + 1.5 * sin(2 * phase))
            dy = (x - pivot_x) * tilt + antennae * (2 * sin(2 * phase))
            bent = np.asarray(warp(ant, dx, dy))
            pose.alpha_composite(Image.fromarray(np.where(((head + antennae) > 0)[:, :, None],
                                                           bent, ant)))
        yield pose


def camouflage_frames(reference, count):
    pixels = np.asarray(reference)
    labels, boxes = components(pixels[:, :, 3])
    leaves = [i for i, (x0, y0, x1, y1, size) in enumerate(boxes[1:], 1)
              if x0 >= 157 or (x0 >= 145 and y0 >= 36) or (x0 >= 120 and y0 >= 59)]
    # The stem passes behind the forefeet; separate it along that contact line.
    stem = Image.new("L", reference.size)
    ImageDraw.Draw(stem).polygon(((81, 77), (91, 64), (105, 57), (119, 53), (132, 52),
                                 (145, 48), (148, 57), (134, 59), (119, 61), (106, 65),
                                 (95, 71), (85, 79)), fill=255)
    fixed = np.isin(labels, leaves) | (np.asarray(stem) != 0)
    dashes = dash_pattern(pixels[:, :, 3] > 40, ~fixed)
    # As in the drawn sequence: solid, dashed silhouette, hidden, dashed, solid.
    gaps = (0, 0, 0.5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.5, 0, 0)
    opacity = (1, 1, 1, 1, 1, 0.55, 0, 0, 0, 0, 0.55, 1, 1, 1, 1, 1)
    for frame in range(count):
        art = pixels.copy()
        visible = opacity[frame] * (1 - gaps[frame] * (1 - dashes))
        art[:, :, 3] = np.where(fixed, pixels[:, :, 3], np.rint(pixels[:, :, 3] * visible))
        yield Image.fromarray(art)


def dash_pattern(ink, region, dash=7.0, gap=4.0):
    """Cut the strokes into dashes by the distance travelled along each stroke."""
    import heapq
    height, width = ink.shape
    distance = np.full(ink.shape, np.inf)
    allowed = ink & region
    steps = [(dy, dx, (dy * dy + dx * dx) ** 0.5)
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    for y, x in zip(*np.nonzero(allowed)):
        if distance[y, x] < np.inf:
            continue
        distance[y, x] = 0
        queue = [(0.0, y, x)]
        while queue:
            d, cy, cx = heapq.heappop(queue)
            if d > distance[cy, cx]:
                continue
            for dy, dx, step in steps:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < height and 0 <= nx < width and allowed[ny, nx] \
                        and d + step < distance[ny, nx]:
                    distance[ny, nx] = d + step
                    heapq.heappush(queue, (d + step, ny, nx))
    # Glow pixels take the position of the nearest stroke pixel.
    for _ in range(8):
        missing = ~np.isfinite(distance) & region
        if not missing.any():
            break
        grown = distance.copy()
        for dy, dx, _ in steps:
            shifted = np.roll(distance, (dy, dx), axis=(0, 1))
            grown = np.where(missing & ~np.isfinite(grown) & np.isfinite(shifted), shifted, grown)
        distance = grown
    phase = np.where(np.isfinite(distance), distance, 0) % (dash + gap)
    # Soft ends keep the cuts anti-aliased.
    edge = np.minimum(phase, dash - phase)
    return np.clip(edge + 0.5, 0, 1)


def sharp_vision_frames(reference, drawn):
    pupil, outline = select_components(
        reference, lambda x0, y0, x1, y1, size: 119 <= x0 and x1 <= 134 and y0 >= 35 and y1 <= 91)
    _, lids = select_components(
        reference, lambda x0, y0, x1, y1, size: 39 <= y0 <= 52 and y1 <= 94 and 91 <= x0 <= 138,
        threshold=150)
    glance = (0, -4, -10, -11, -6, 1, 8, 10, 7, 3, 0, 0, 2, 4, 3, 1)
    for frame, (look, pose) in enumerate(zip(glance, drawn)):
        if 8 <= frame <= 11:
            art = lids.copy()
            if frame != 10:
                # Restore the drawn closing stroke and the iris fragments below it,
                # using one registration against the stationary card contours.
                slit, _ = select_components(
                    pose, lambda x0, y0, x1, y1, size: x0 >= 85 and y0 >= 73 and y1 < 94,
                    threshold=150)
                slit = slit.transform(reference.size, Image.Transform.AFFINE,
                                      (0.77, 0, 26, 0, 0.78, 21),
                                      Image.Resampling.BICUBIC)
                art.alpha_composite(restyle(slit))
            yield art
        elif look:
            art = outline.copy()
            art.alpha_composite(pupil, (look, 0))
            yield art
        else:
            yield reference


def poisonous_frames(reference, count):
    drop, frog = select_components(
        reference, lambda x0, y0, x1, y1, size: x0 >= 162 and y0 >= 25 and y1 < 60,
        threshold=210)
    spots, _ = select_components(
        frog, lambda x0, y0, x1, y1, size: 95 <= x0 and x1 <= 136 and 24 <= y0 and y1 <= 57)
    spot_ink = (coverage(spots) > 0)[:, :, None]
    frog_core, drop_core = coverage(frog), coverage(drop)
    ink = np.array(INK, dtype=np.float32)
    dark_green = np.array((6, 43, 13))
    fall = (0, 3, 7, 12, 19, 28, 40, 62, 77, 93, 113)
    for frame in range(count):
        shade = 0.94 * (1 - cos(tau * frame / count)) / 2
        colors = np.where(spot_ink, (1 - shade) * ink + shade * dark_green, ink).astype(np.float32)
        core = frog_core.copy()
        if frame < len(fall):
            moved = np.zeros_like(drop_core)
            moved[fall[frame]:] = drop_core[:drop_core.shape[0] - fall[frame]]
            core = np.maximum(core, moved)
        yield light(core, colors)


def hibernation_frames(reference, count):
    letters = []
    scale = 4
    for x, y, width, height in ((175, 23, 7, 6), (187, 14, 9, 7), (202, 5, 11, 9)):
        shape = Image.new("L", (reference.width * scale, reference.height * scale))
        vertices = ((x, y), (x + width, y), (x, y + height), (x + width, y + height))
        ImageDraw.Draw(shape).line([(px * scale, py * scale) for px, py in vertices],
                                   fill=255, width=6, joint="curve")
        letters.append(glowing_ink(shape, reference.size, INK))
    for frame in range(count):
        art = reference.copy()
        for start, letter in zip((2, 5, 8), letters):
            opacity = min(1, (frame - start + 1) / 2, (count - frame) / 4)
            if opacity > 0:
                overlay = letter.copy()
                overlay.putalpha(letter.getchannel("A").point(lambda value: round(value * opacity)))
                art.alpha_composite(overlay)
        yield art


def predator_frames(reference, count):
    incisors, fangs = select_components(reference, lambda x0, y0, x1, y1, size: x0 >= 22 and x1 <= 40)
    upper, lower = select_components(fangs, lambda x0, y0, x1, y1, size: y1 < 35)
    top_teeth, bottom_teeth = select_components(incisors, lambda x0, y0, x1, y1, size: y1 < 35)
    # Incisor roots are on rows 8 and 62; both meet on row 35.
    closed = 27
    closure = (0, 3, 7, 12, 19, closed, closed, closed, 23, 18, 14, 10, 7, 4, 2, 0)
    for distance in closure[:count]:
        if distance == 0:
            yield reference
            continue
        art = Image.new("RGBA", reference.size)
        teeth_visibility = min(1, (closed - distance) / 13)
        if teeth_visibility:
            for teeth, dy in ((top_teeth, distance), (bottom_teeth, -distance)):
                teeth = teeth.copy()
                teeth.putalpha(teeth.getchannel("A").point(lambda value: round(value * teeth_visibility)))
                art.alpha_composite(teeth, (0, dy))
        pixels = np.zeros_like(np.asarray(art))
        for jaw, dy in ((upper, distance), (lower, -distance)):
            moving = np.asarray(translate(jaw, (0, dy)))
            # Overlapping ink must not make either fang wider.
            pixels = np.where(moving[:, :, 3:] > pixels[:, :, 3:], moving, pixels)
        art.alpha_composite(Image.fromarray(pixels))
        yield art


def fat_frames(reference, count):
    belly, body = select_components(
        reference, lambda x0, y0, x1, y1, size: 17 <= x0 <= 22 and 45 <= x1 <= 52 and y1 < 39)
    arc, fixed = coverage(belly), coverage(body)
    # Trace the belly stroke from the centre of its chord: midline and width.
    start, end = np.array((19.5, 21.5)), np.array((44.0, 35.5))
    centre = (start + end) / 2
    first = np.arctan2(*(start - centre)[::-1])
    last = np.arctan2(*(end - centre)[::-1]) + tau
    radii = np.arange(0, 32, 0.25)
    midline, widths = [], []
    for angle in np.linspace(first, last, 160):
        direction = np.array((cos(angle), sin(angle)))
        x, y = (centre[:, None] + direction[:, None] * radii).round().astype(int)
        inside = (0 <= x) & (x < arc.shape[1]) & (0 <= y) & (y < arc.shape[0])
        ink = np.where(inside, arc[y.clip(0, arc.shape[0] - 1), x.clip(0, arc.shape[1] - 1)], 0)
        if ink.sum() < 0.5:
            continue
        distance = (ink * radii).sum() / ink.sum()
        if distance < 6:
            continue
        midline.append(centre + direction * distance)
        widths.append((ink.sum() * 0.25, angle))
    midline = np.array(midline)
    tangent = np.gradient(midline, axis=0)
    tangent /= np.hypot(*tangent.T)[:, None]
    # A ray crossing the stroke obliquely sees it wider than it is.
    widths = np.array([width * abs(cos(angle) * t[1] - sin(angle) * t[0])
                       for (width, angle), t in zip(widths, tangent)])
    normal = np.array((-(end - start)[1], (end - start)[0])) / np.hypot(*(end - start))
    offset = (midline - start) @ normal
    scale = 4
    for frame in range(count):
        # Hollow first, then the belly fills out to the card drawing.
        depth = -0.45 + 1.45 * smoothstep(frame / 11)
        points = midline + ((depth - 1) * offset)[:, None] * normal
        stroke = Image.new("L", (arc.shape[1] * scale, arc.shape[0] * scale))
        draw = ImageDraw.Draw(stroke)
        for (x0, y0), (x1, y1), w0, w1 in zip(points, points[1:], widths, widths[1:]):
            for t in np.linspace(0, 1, 6):
                x, y, r = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, (w0 + (w1 - w0) * t) / 2
                draw.ellipse(((x - r) * scale, (y - r) * scale, (x + r) * scale, (y + r) * scale),
                             fill=255)
        core = np.asarray(stroke.resize(arc.shape[::-1], Image.Resampling.LANCZOS),
                          dtype=np.float32) / 255
        # The traced stroke hands over to the card's own arc as the belly fills.
        settle = smoothstep((frame - 8) / 3)
        core = core * (1 - settle) + arc * settle
        yield light(np.maximum(fixed, core))


def fixed_ground(art, reference, start, end):
    # Blend above the base where loose dirt or bent blades meet the ground.
    weight = smoothstep((np.arange(art.height) - start) / (end - start))
    blend = Image.fromarray(np.broadcast_to(np.rint(weight[:, None] * 255).astype(np.uint8),
                                           (art.height, art.width)).copy())
    return Image.composite(reference, art, blend)


def stabilized_frames(name, reference, drawn):
    target = mask(reference)
    first = mask(drawn[0])
    for frame, art in enumerate(drawn):
        alpha = mask(art)
        if name == "mimicry":
            # The tail changes into a haunch, so track the inside of the
            # lower curl rather than chasing the ears or the tip of the tail.
            if frame in (0, 1, 2, 3, 4, 14, 15):
                dx, dy = anchor_shift(first, alpha, (80, 57, 136, 101), 20)
            else:
                # The hare's lower curl is the bent hind leg.
                dx, dy = anchor_shift(mask(drawn[8]), alpha, (100, 72, 152, 108), 18)
            if frame in (1, 2, 15):
                # The matching lizard poses have a shorter torso than the
                # card drawing. Open up the torso without lifting the curl.
                scale = 1.12 if frame != 2 else 1.07
                pose = art.resize((art.width, round(art.height * scale)), Image.Resampling.LANCZOS)
                art = Image.new("RGBA", art.size)
                art.alpha_composite(pose, (dx, dy + round(104 * (1 - scale))))
            else:
                art = translate(art, (dx, dy))
        elif name == "burrowing":
            # Keep the hole at a fixed height without dragging the mole back
            # down every time it rises or flings dirt.
            _, _, _, bottom = core_bounds(alpha, (52, 73, 198, 115))
            art = translate(art, (0, 104 - bottom))
        elif name == "piracy" and frame < 3:
            dx, dy = anchor_shift(target, alpha, (104, 88, 158, 109), 9)
            art = translate(art, (dx, dy))
        elif name == "grazing":
            # Register by the roots, not the raised foot.
            art = translate(art, anchor_shift(target, alpha, (75, 96, 187, 111), 18))
        result = restyle(art)
        if name == "grazing":
            # Keep the ground level, the lowest point of the grass, on the card's row.
            ground = np.nonzero((target > 150 / 255).any(axis=1))[0].max()
            lowest = np.nonzero((mask(relight(result)) > 150 / 255).any(axis=1))[0].max()
            result = translate(result, (0, int(ground - lowest)))
        elif name == "burrowing":
            result = fixed_ground(result, reference, 90, 96)
        yield result
