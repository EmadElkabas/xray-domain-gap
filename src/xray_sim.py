"""Simulate metal screws in X-ray images, rendered in different image domains."""
import cv2
import numpy as np

SIZE = 640            # image size [px]
PIXEL_MM = 0.4        # assumed pixel size at the patient [mm]
MU_METAL = 0.34       # approx. attenuation of titanium at 60 keV [1/mm]


def background_line_integral(gray):
    """Pseudo line integral from a displayed X-ray (bright = more attenuation)."""
    g = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return 3.0 * g.astype(np.float32) / 255.0


def screw_thickness(center, angle, length_mm, radius_mm):
    """Metal thickness [mm] along each ray for one threaded screw."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dx, dy = (x - center[0]) * PIXEL_MM, (y - center[1]) * PIXEL_MM
    along = dx * np.cos(angle) + dy * np.sin(angle)
    across = -dx * np.sin(angle) + dy * np.cos(angle)
    s = along + length_mm / 2                                 # 0 = head, L = tip
    radius = radius_mm * (1 + 0.15 * np.sin(2 * np.pi * s / 2.0))   # thread
    radius = np.where(s < 5.0, 1.8 * radius_mm, radius)             # head
    radius = np.where(s > length_mm - 4.0, radius * (length_mm - s) / 4.0, radius)
    radius = np.where((s >= 0) & (s <= length_mm), radius, 0.0)
    return 2 * np.sqrt(np.clip(radius ** 2 - across ** 2, 0, None))


def make_scene(gray, rng):
    """Return the total line integral and the boxes [x1, y1, x2, y2] of all screws."""
    p, boxes = background_line_integral(gray), []
    for _ in range(rng.integers(1, 5)):
        t = screw_thickness(rng.uniform(100, SIZE - 100, 2), rng.uniform(0, 2 * np.pi),
                            rng.uniform(25, 50), rng.uniform(1.8, 3.0))
        p = p + MU_METAL * t                                  # line integrals add up
        ys, xs = np.where(t > 0)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return p, np.array(boxes, dtype=float)


def acquire(p, photons, rng):
    """Beer-Lambert law with photon noise; returns the measured line integral."""
    counts = rng.poisson(photons * np.exp(-p))
    return -np.log(np.maximum(counts, 1) / photons)


def to_uint8(x, low, high):
    return (np.clip((x - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def render(p, domain, rng):
    """Render the SAME scene as it would look in one image domain."""
    q = acquire(p, 300 if domain == "low_dose" else 20000, rng)
    img = to_uint8(q, 0.0, 6.0)                               # unprocessed line integral
    if domain in ("unprocessed", "low_dose"):
        return img
    if domain == "processed":                                 # local contrast enhancement
        return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(img)
    if domain == "intensity":                                 # before the log: metal is dark
        return to_uint8(np.exp(-q), 0.0, 1.0)
    raise ValueError(f"Unknown domain: {domain}")


DOMAINS = ["unprocessed", "processed", "low_dose", "intensity"]
