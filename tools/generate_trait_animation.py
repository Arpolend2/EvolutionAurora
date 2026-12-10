from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image

from cooperation_artwork import cooperation_frames
from large_artwork import large_frames
from scavenger_artwork import scavenger_frames
from stabilized_artwork import (camouflage_frames, communication_frames, fat_frames, hibernation_frames, poisonous_frames,
                                predator_frames, relight, sharp_vision_frames, stabilized_frames, symbiosis_frames)
from swimming_artwork import draw_swimming_frame
from tail_loss_artwork import tail_loss_frames


ROOT = Path(__file__).resolve().parent.parent
CARDS = ROOT / "assets" / "cards"
OUTPUT = ROOT / "assets" / "art"
DRAWN_FRAMES = ROOT / "tools" / "animation_frames"
FRAME_COUNT = 16
RUNNING_FRAME_COUNT = 96
# Frame 0 shows pose 1 where the hare stands on the static card.
RUNNING_START_POSE = 1
RUNNING_START_X = 47
RUNNING_GROUND = 101
RUNNING_PATH = 410
RUNNING_CROSSINGS = 4
PIRACY_FRAME_COUNT = 24
COLUMNS = 8
NAMES = (
    "swimming", "large", "cooperation", "parasite", "running", "mimicry",
    "scavenger", "symbiosis", "piracy", "tail-loss", "communication",
    "grazing", "hibernation", "poisonous", "burrowing", "camouflage",
    "sharp-vision", "predator", "fat",
)
CALIBRATED_NAMES = (
    "cooperation", "parasite", "mimicry",
    "piracy",
    "burrowing",
    "grazing",
)
CARD_FIRST_FRAME_NAMES = (
    "mimicry", "scavenger", "symbiosis", "piracy", "tail-loss",
    "communication", "grazing", "hibernation", "poisonous", "camouflage",
    "sharp-vision", "predator",
)
CARD_ANIMATIONS = {
    "scavenger": scavenger_frames,
    "symbiosis": symbiosis_frames,
    "communication": communication_frames,
    "tail-loss": tail_loss_frames,
    "camouflage": camouflage_frames,
    "poisonous": poisonous_frames,
    "hibernation": hibernation_frames,
    "predator": predator_frames,
    "fat": fat_frames,
}
RESTYLED_NAMES = ("mimicry", "piracy", "grazing", "burrowing")


def illustration(path, box):
    pixels = np.asarray(Image.open(path).convert("RGBA").crop(box), dtype=np.float32)
    background = np.array([1, 32, 1], dtype=np.float32)
    alpha = np.max(np.maximum(pixels[:, :, :3] - background, 0) / (255 - background), axis=2)
    rgb = np.zeros_like(pixels[:, :, :3])
    np.divide(pixels[:, :, :3] - background * (1 - alpha[:, :, None]),
              alpha[:, :, None], out=rgb, where=alpha[:, :, None] > 0)
    rgba = np.concatenate((np.clip(rgb, 0, 255), (alpha * pixels[:, :, 3])[:, :, None]), axis=2)
    return Image.fromarray(rgba.astype(np.uint8), "RGBA")


@lru_cache(maxsize=2)
def drawn_frames(name):
    with Image.open(DRAWN_FRAMES / (name + ".png")) as sheet:
        if sheet.width % 4 or sheet.height % 4:
            raise ValueError("Invalid animation sheet dimensions: " + name)
        width, height = sheet.width // 4, sheet.height // 4
        frames = tuple(sheet.crop(((i % 4) * width, (i // 4) * height,
                                   (i % 4 + 1) * width, (i // 4 + 1) * height))
                       for i in range(16))
    if name == "running":
        return tuple(frame.resize((156, 156), Image.Resampling.LANCZOS) for frame in frames)
    return frames


def lowest_row(alpha):
    return int(np.nonzero(alpha.max(axis=1) > 0.47)[0].max())


def planted_step(before, after):
    """Horizontal step that keeps the foot on the ground still, or None in flight."""
    best_overlap, best_step = 0, None
    for step in range(-4, 56):
        shifted = np.zeros_like(after)
        if step >= 0:
            shifted[:, step:] = after[:, :after.shape[1] - step]
        else:
            shifted[:, :step] = after[:, -step:]
        overlap = np.minimum(before, shifted).sum() / max(1e-6, min(before.sum(), after.sum()))
        if overlap > best_overlap:
            best_overlap, best_step = overlap, step
    return best_step if best_overlap >= 0.45 and best_step >= 3 else None


@lru_cache(maxsize=1)
def running_track():
    alphas = [np.asarray(frame)[:, :, 3].astype(np.float32) / 255
              for frame in drawn_frames("running")]
    bottoms = [lowest_row(alpha) for alpha in alphas]
    feet = [alpha[bottom - 7:bottom + 2] for alpha, bottom in zip(alphas, bottoms)]
    steps = [planted_step(feet[p], feet[(p + 1) % 16]) for p in range(16)]
    cycles = RUNNING_FRAME_COUNT // 16
    planted = sum(step for step in steps if step is not None)
    flight = (RUNNING_CROSSINGS * RUNNING_PATH / cycles - planted) / steps.count(None)
    track, distance = [], 0.0
    for frame in range(RUNNING_FRAME_COUNT):
        pose = (frame + RUNNING_START_POSE) % 16
        x = (RUNNING_START_X + 156 + round(distance)) % RUNNING_PATH - 156
        track.append((x, RUNNING_GROUND - bottoms[pose]))
        step = steps[pose]
        distance += flight if step is None else step
    return tuple(track)


def drawn_animation(size, name, frame):
    result = Image.new("RGBA", size)
    if name == "running":
        pose = (frame + RUNNING_START_POSE) % 16
        x, y = running_track()[frame]
    elif name == "piracy":
        if frame >= 16:
            return result
        pose = frame
        progress = max(0, (frame - 3) / 12)
        x = round(62 - 80 * progress)
        y = round(2 - 145 * progress ** 2.5)
    else:
        pose = frame
        if name == "mimicry":
            pose = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9, 7, 5, 3, 1)[frame]
        art = drawn_frames(name)[pose]
        if art.size == size:
            return art
        side = min(size)
        art = art.resize((side, side), Image.Resampling.LANCZOS)
        result.alpha_composite(art, ((size[0] - side) // 2, (size[1] - side) // 2))
        return result
    result.alpha_composite(drawn_frames(name)[pose], (x, y))
    return result


def calibration(reference, sample):
    def bounds(image):
        return image.getchannel("A").point(lambda value: 255 if value > 100 else 0).getbbox()

    target, source = bounds(reference), bounds(sample)
    if not target or not source:
        raise ValueError("Cannot align an empty illustration")
    scale = min((target[2] - target[0]) / (source[2] - source[0]),
                (target[3] - target[1]) / (source[3] - source[1]))
    x = round((target[0] + target[2] - scale * (source[0] + source[2])) / 2)
    y = round(target[3] - scale * source[3])
    return scale, x, y


def align_art(art, size, alignment):
    if not alignment:
        return art
    scale, x, y = alignment
    art = art.resize((round(size[0] * scale), round(size[1] * scale)),
                     Image.Resampling.LANCZOS)
    aligned = Image.new("RGBA", size)
    aligned.alpha_composite(art, (x, y))
    return aligned


def card_illustration(name):
    if name == "predator":
        path, box = CARDS / "large-predator.png", (10, 768, 140, 916)
    elif name == "fat":
        path, box = CARDS / "large-fat.png", (450, 776, 606, 916)
    else:
        candidates = sorted(CARDS.glob(name + "-*.png"))
        if not candidates:
            raise FileNotFoundError(name)
        path = candidates[0]
        box = (0, 160 if name == "large" else 200, 612, 516)
    return illustration(path, box)


def generate(name):
    image = card_illustration(name)
    size = ((image.width + 1) // 2, (image.height + 1) // 2) if name in ("predator", "fat") \
        else (250, round(image.height * 250 / image.width))
    reference = image.resize(size, Image.Resampling.LANCZOS)
    alignment = None
    if name in CALIBRATED_NAMES:
        sample_frame = 8 if name == "burrowing" else 0
        alignment = calibration(reference, drawn_animation(size, name, sample_frame))
    frame_count = (RUNNING_FRAME_COUNT if name == "running"
                   else PIRACY_FRAME_COUNT if name == "piracy" else FRAME_COUNT)
    sheet = Image.new("RGBA", (size[0] * COLUMNS, size[1] * (frame_count // COLUMNS)))
    prepared = large_frames(reference) if name == "large" else None
    if name == "cooperation":
        drawn = [align_art(drawn_animation(size, name, frame), size, alignment)
                 for frame in range(frame_count)]
        prepared = cooperation_frames(reference, drawn)
        alignment = None
    elif name == "sharp-vision":
        drawn = [drawn_animation(size, name, frame) for frame in range(frame_count)]
        prepared = sharp_vision_frames(reference, drawn)
    elif name in CARD_ANIMATIONS:
        prepared = CARD_ANIMATIONS[name](reference, frame_count)
    elif name in RESTYLED_NAMES:
        drawn = [align_art(drawn_animation(size, name, frame), size, alignment)
                 for frame in range(frame_count)]
        prepared = stabilized_frames(name, reference, drawn)
        alignment = None
    for frame in range(frame_count):
        if name == "swimming":
            art = draw_swimming_frame(size, frame) if frame else reference
        elif prepared is not None:
            art = next(prepared)
        else:
            art = drawn_animation(size, name, frame)
        if alignment:
            art = align_art(art, size, alignment)
        if name in CARD_FIRST_FRAME_NAMES and frame == 0 and name != "poisonous":
            art = reference
        if prepared is not None and name != "poisonous":
            # Pieces are moved, cut and faded as strokes only; the glow of the
            # whole scene is drawn again so no halo is clipped or doubled.
            art = relight(art)
        sheet.paste(art, ((frame % COLUMNS) * size[0], (frame // COLUMNS) * size[1]))
    sheet.save(OUTPUT / ("animated-" + name + ".png"), optimize=True)
    print(name, size)


if __name__ == "__main__":
    for name in NAMES:
        generate(name)
