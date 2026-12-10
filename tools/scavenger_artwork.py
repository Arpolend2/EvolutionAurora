import numpy as np
from PIL import Image, ImageDraw

from cooperation_artwork import components


def scavenger_frames(reference, count):
    """Hide bones from the card illustration without redrawing the skeleton."""
    pixels = np.asarray(reference)
    # Regions follow the gaps and joints of the 250 x 129 card crop.
    # The unmarked area is the spine, which outlasts the limbs and the ribs.
    gone = Image.new("L", reference.size, 11)
    draw = ImageDraw.Draw(gone)
    for frame, region in (
            (2, ((0, 0), (89, 0), (89, 26), (82, 35), (77, 48), (73, 71), (0, 71))),
            # Hind shins and feet, then the rest of the hind legs.
            (3, ((60, 75), (76, 80), (88, 85), (90, 106), (90, 128), (60, 128))),
            (6, ((91, 83), (101, 82), (117, 102), (119, 128), (91, 128))),
            (5, ((64, 77), (85, 55), (91, 51), (94, 59), (91, 70), (82, 82), (64, 83))),
            (7, ((83, 30), (93, 28), (98, 34), (103, 44), (107, 55), (108, 80), (102, 83), (92, 87),
                 (91, 67), (90, 55), (80, 42))),
            # Far foreleg, rib cage, then near foreleg and shoulder.
            (8, ((134, 68), (140, 62), (170, 87), (178, 113), (138, 113))),
            (9, ((99, 32), (110, 26), (127, 29), (133, 34), (136, 43),
                 (132, 61), (98, 69), (96, 52))),
            (10, ((130, 32), (140, 30), (149, 45), (143, 59), (135, 68),
                  (133, 86), (151, 115), (120, 115), (122, 64), (133, 45))),
            (12, ((137, 24), (147, 11), (166, 1), (197, 1), (197, 40), (149, 39))),
    ):
        draw.polygon(region, fill=frame)

    labels, boxes = components(pixels[:, :, 3], threshold=135)
    skull = max((i for i, box in enumerate(boxes[1:], 1) if box[0] >= 151 and box[3] < 35),
                key=lambda i: boxes[i][4])
    hidden_at = np.where(labels == skull, 13, np.asarray(gone))
    for frame in range(count):
        yield Image.fromarray(np.where((hidden_at > frame)[:, :, None], pixels, 0))
