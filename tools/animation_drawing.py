import numpy as np


SUPERSAMPLE = 5
T = np.linspace(0, 1, 41)[:, None]
BEZIER = np.hstack(((1 - T)**3, 3 * (1 - T)**2 * T, 3 * (1 - T) * T**2, T**3))


def stroke(draw, controls, widths, span=(0, 1)):
    points = np.concatenate([BEZIER @ controls[i:i + 4]
                             for i in range(0, len(controls) - 1, 3)])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    length, indices = np.unique(distance, return_index=True)
    points = points[indices]
    start, end = span
    samples = np.linspace(start * length[-1], end * length[-1], 90)
    center = np.column_stack([np.interp(samples, length, points[:, i]) for i in range(2)])
    tangent = np.gradient(center, axis=0)
    normal = tangent[:, [1, 0]] * (-1, 1) / np.linalg.norm(tangent, axis=1)[:, None]
    width = np.interp(np.linspace(0, 1, len(samples)), np.linspace(0, 1, len(widths)), widths)
    offset = normal * (width[:, None] / 2)
    polygon = np.rint(np.vstack((center + offset, (center - offset)[::-1])) * SUPERSAMPLE)
    draw.polygon([tuple(point) for point in polygon], fill=255)


def through(points):
    """Catmull-Rom curve through the points, as cubic Bezier controls."""
    points = np.asarray(points, dtype=float)
    padded = np.vstack((2 * points[0] - points[1], points, 2 * points[-1] - points[-2]))
    controls = [points[0]]
    for i in range(1, len(padded) - 2):
        controls += [padded[i] + (padded[i + 1] - padded[i - 1]) / 6,
                     padded[i + 1] - (padded[i + 2] - padded[i]) / 6, padded[i + 1]]
    return np.array(controls)
