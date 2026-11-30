"""Procedural masks are conditions, not learned GAN textures."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.morphology import skeletonize


def generate(kind="ellipse", size=64, seed=42, angle=0, width=4, irregularity=0.25):
    rng = np.random.default_rng(seed)
    m = np.zeros((size, size), np.uint8)
    c = size // 2
    if kind == "ellipse":
        cv2.ellipse(m, (c, c), (max(1, size // 5), max(1, width)), angle, 0, 360, 1, -1)
    elif kind in ("polyline", "bezier", "branching"):
        pts = np.array(
            [
                [size * 0.15, c],
                [size * 0.35, c - size * 0.2],
                [size * 0.65, c + size * 0.2],
                [size * 0.85, c],
            ]
        )
        if kind == "bezier":
            t = np.linspace(0, 1, 100)[:, None]
            pts = (
                (1 - t) ** 3 * pts[0]
                + 3 * (1 - t) ** 2 * t * pts[1]
                + 3 * (1 - t) * t**2 * pts[2]
                + t**3 * pts[3]
            )
        cv2.polylines(m, [pts.astype(np.int32)], False, 1, max(1, width))
        if kind == "branching":
            for dx in [-1, 1]:
                cv2.line(m, (c, c), (c + dx * size // 4, c - size // 4), 1, max(1, width // 2))
    elif kind == "polygon":
        theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        r = size * 0.25 * rng.uniform(1 - irregularity, 1 + irregularity, 12)
        pts = np.column_stack([c + r * np.cos(theta), c + r * np.sin(theta)]).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    elif kind in ("noise", "perlin"):
        # Smooth lattice gradient noise (Perlin), distinct from Gaussian pixel noise.
        n = 4
        angles = rng.uniform(0, 2 * np.pi, (n + 1, n + 1))
        gradients = np.stack([np.cos(angles), np.sin(angles)], -1)
        yy, xx = np.mgrid[0:size, 0:size] * n / size
        yi, xi = yy.astype(int), xx.astype(int)
        fy, fx = yy - yi, xx - xi
        fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
        values = []
        for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            g = gradients[yi + dy, xi + dx]
            values.append(g[..., 0] * (fx - dx) + g[..., 1] * (fy - dy))
        a = values[0] * (1 - fade(fx)) + values[1] * fade(fx)
        b = values[2] * (1 - fade(fx)) + values[3] * fade(fx)
        noise = a * (1 - fade(fy)) + b * fade(fy)
        disk = (xx / n - 0.5) ** 2 + (yy / n - 0.5) ** 2 < 0.16
        m = ((noise > np.quantile(noise, 0.55)) & disk).astype(np.uint8)
    elif kind == "compound":
        m = generate("ellipse", size, seed) | generate("branching", size, seed)
    else:
        raise ValueError(f"Unknown morphology: {kind}")
    if angle and kind != "ellipse":
        m = cv2.warpAffine(
            m, cv2.getRotationMatrix2D((c, c), angle, 1), (size, size), flags=cv2.INTER_NEAREST
        )
    return m.astype(bool)


def transform(mask, scale=1, angle=0, elastic=0, operation=None, seed=42):
    h, w = mask.shape
    m = cv2.warpAffine(
        mask.astype(np.uint8),
        cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale),
        (w, h),
        flags=cv2.INTER_NEAREST,
    )
    if elastic:
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[:h, :w]
        dy = gaussian_filter(rng.normal(size=(h, w)), 3) * elastic
        dx = gaussian_filter(rng.normal(size=(h, w)), 3) * elastic
        m = map_coordinates(m, [yy + dy, xx + dx], order=0, mode="constant")
    if operation in ("erode", "dilate"):
        fn = cv2.erode if operation == "erode" else cv2.dilate
        m = fn(m, np.ones((3, 3), np.uint8))
    elif operation == "skeleton":
        m = skeletonize(m > 0).astype(np.uint8)
    elif operation is not None:
        raise ValueError("Unsupported morphology operation")
    return m > 0
