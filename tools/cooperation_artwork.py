import numpy as np
from PIL import Image, ImageFilter

from large_artwork import glowing_ink


SCALE = 4
INK = (232, 255, 240)
PILE_TOP = 80
SPLIT_X = 132
# Along each back the body follows the hind leg; towards the head it keeps the
# drawn bite motion. (back x, head x) per mouse.
BLEND_X = ((58, 104), (194, 150))


def components(alpha, threshold=110):
    mask = alpha > threshold
    labels = np.zeros(mask.shape, dtype=int)
    boxes = [None]
    for y, x in zip(*np.nonzero(mask)):
        if labels[y, x]:
            continue
        index = len(boxes)
        labels[y, x] = index
        queue, points = [(y, x)], []
        while queue:
            cy, cx = queue.pop()
            points.append((cy, cx))
            for ny in range(max(cy - 1, 0), min(cy + 2, mask.shape[0])):
                for nx in range(max(cx - 1, 0), min(cx + 2, mask.shape[1])):
                    if mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = index
                        queue.append((ny, nx))
        points = np.array(points)
        boxes.append((points[:, 1].min(), points[:, 0].min(),
                      points[:, 1].max(), points[:, 0].max(), len(points)))
    # Glow pixels belong to the nearest line.
    for _ in range(12):
        grown = labels.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = np.roll(labels, (dy, dx), axis=(0, 1))
            grown = np.where((grown == 0) & (shifted > 0), shifted, grown)
        labels = grown
    return labels, boxes


def parts(boxes):
    """Split components into per-mouse body, hind leg parts, eyes, crumbs and pile."""
    result = {"pile": [], "crumbs": [], "body": [[], []], "legs": [[], []]}
    for side in (0, 1):
        mine = [(index, box) for index, box in enumerate(boxes[1:], 1)
                if box[1] < PILE_TOP and ((box[0] + box[2]) / 2 < SPLIT_X) == (side == 0)]
        large = sorted((item for item in mine if item[1][4] >= 60),
                       key=lambda item: -item[1][4])
        small = sorted((item for item in mine if item[1][4] < 60), key=lambda item: item[1][1])
        result["body"][side] = [large[0][0]] + [index for index, box in small[:1]
                                                if box[4] >= 10]
        result["legs"][side] = [index for index, _ in large[1:3]]
        result["crumbs"] += [index for index, box in small[1:]] + \
            [index for index, box in small[:1] if box[4] < 10]
    result["pile"] = [index for index, box in enumerate(boxes[1:], 1) if box[1] >= PILE_TOP]
    return result


def anchor(boxes, indices):
    boxes = [boxes[index] for index in indices]
    return np.array((sum((box[0] + box[2]) / 2 * box[4] for box in boxes)
                     / sum(box[4] for box in boxes),
                     max(box[3] for box in boxes)), dtype=float)


def warp(pixels, dx, dy):
    image = Image.fromarray(pixels.astype(np.uint8), "RGBA")
    big = np.asarray(image.resize((image.width * SCALE, image.height * SCALE),
                                  Image.Resampling.LANCZOS), dtype=float)
    big = big.copy()
    big[:, :, :3] *= big[:, :, 3:] / 255
    dx = np.kron(dx, np.ones((SCALE, SCALE))) * SCALE
    dy = np.kron(dy, np.ones((SCALE, SCALE))) * SCALE
    height, width = dx.shape
    ys, xs = np.mgrid[0:height, 0:width].astype(float)
    sx, sy = np.clip(xs - dx, 0, width - 1), np.clip(ys - dy, 0, height - 1)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (sx - x0)[:, :, None], (sy - y0)[:, :, None]
    result = ((big[y0, x0] * (1 - fx) + big[y0, x1] * fx) * (1 - fy)
              + (big[y1, x0] * (1 - fx) + big[y1, x1] * fx) * fy)
    alpha = result[:, :, 3:]
    np.divide(result[:, :, :3] * 255, alpha, out=result[:, :, :3], where=alpha > 0)
    big = Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), "RGBA")
    return big.resize(image.size, Image.Resampling.LANCZOS)


def restyle(moving, still):
    """Give redrawn bodies the line weight and halo of the static card."""
    core = np.asarray(moving)[:, :, 3].astype(float)
    core = np.clip((core - 60) * (255 / 140), 0, 255).astype(np.uint8)
    mask = Image.fromarray(core, "L").filter(ImageFilter.GaussianBlur(0.35))
    art = glowing_ink(mask, moving.size, INK)
    art.alpha_composite(still)
    return art


def cooperation_frames(reference, drawn):
    """Drawn bite poses re-anchored on the static pile and hind legs of the card."""
    static = np.asarray(reference)
    static_labels, static_boxes = components(static[:, :, 3])
    static_parts = parts(static_boxes)
    fixed = np.isin(static_labels, static_parts["pile"] + static_parts["legs"][0]
                    + static_parts["legs"][1])
    still = Image.fromarray((static * fixed[:, :, None]).astype(np.uint8), "RGBA")

    first_labels, first_boxes = components(np.asarray(drawn[0])[:, :, 3])
    first_parts = parts(first_boxes)
    head_shift = [anchor(static_boxes, static_parts["body"][side][1:])
                  - anchor(first_boxes, first_parts["body"][side][1:]) for side in (0, 1)]

    analysed = []
    for art in drawn:
        pixels = np.asarray(art, dtype=float)
        labels, boxes = components(pixels[:, :, 3])
        analysed.append((pixels, labels, boxes, parts(boxes)))

    columns = np.arange(reference.width, dtype=float)[None, :]
    for frame in range(len(drawn)):
        if frame == 0:
            yield reference
            continue
        result = Image.new("RGBA", reference.size)
        for side in (0, 1):
            # A body clipped by the top edge borrows the same side from the
            # previous frame of the same bite phase.
            source = frame
            while source > 1 and min(analysed[source][2][index][1] for index
                                     in analysed[source][3]["body"][side]) <= 0:
                source -= 2
            pixels, labels, boxes, frame_parts = analysed[source]
            leg_shift = (anchor(static_boxes, static_parts["legs"][side])
                         - anchor(boxes, frame_parts["legs"][side]))
            back, head = BLEND_X[side]
            blend = np.clip((columns - back) / (head - back), 0, 1)
            blend = np.broadcast_to(blend * blend * (3 - 2 * blend), labels.shape)
            dx = leg_shift[0] * (1 - blend) + head_shift[side][0] * blend
            dy = leg_shift[1] * (1 - blend) + head_shift[side][1] * blend
            owner = np.isin(labels, frame_parts["body"][side])
            result.alpha_composite(warp(pixels * owner[:, :, None], dx, dy))
        pixels, labels, boxes, frame_parts = analysed[frame]
        crumbs = np.isin(labels, frame_parts["crumbs"])
        result.alpha_composite(Image.fromarray(
            (pixels * crumbs[:, :, None]).astype(np.uint8), "RGBA"))
        yield restyle(result, still)
