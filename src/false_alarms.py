"""How often does each model 'see' a screw in X-rays that contain no screws?

Same 234 test X-rays, styles and noise seeds as the other tests, but without screws,
so every detection is false. No training.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from ultralytics import YOLO
from compare_fixes import SETS, blur_and_scatter, intensity_to_log
from make_dataset import backgrounds, find_dataset
from xray_sim import acquire, background_line_integral, render, to_uint8

RUNS = {"baseline": ["baseline", "none_s1", "none_s2"],
        "contrast": ["contrast", "contrast_s1", "contrast_s2"],
        "invert": ["invert", "invert_s1", "invert_s2"],
        "robust": ["robust", "robust_s1", "robust_s2"]}
CONF = 0.25


def all_styles(job):
    """One screw-free X-ray in every style, with the noise seeds of the normal test sets."""
    i, path = job
    p = background_line_integral(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
    out = {d: render(p, d, np.random.default_rng([103, i]))
           for d in ("unprocessed", "processed", "low_dose", "intensity")}
    out["intensity_log"] = intensity_to_log(out["intensity"])
    out["inverted"] = 255 - out["unprocessed"]
    out["dose_30"] = to_uint8(acquire(p, 30, np.random.default_rng([200, i])), 0.0, 6.0)
    out["unseen"] = blur_and_scatter(p, np.random.default_rng([300, i]))
    return out


def count_boxes(net, images):
    """Number of detections in every image."""
    counts = []
    for s in range(0, len(images), 16):
        batch = [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) for g in images[s:s + 16]]
        counts += [len(r.boxes) for r in net.predict(batch, imgsz=640, conf=CONF, device=0,
                                                     verbose=False)]
    return counts


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        images = list(pool.map(all_styles, enumerate(backgrounds(find_dataset(), "test"))))
    print(f"{len(images)} X-rays without screws", flush=True)
    rows = []
    for model, runs in RUNS.items():
        for run in runs:
            net = YOLO(f"runs/{run}/weights/best.pt")
            for s in SETS:
                c = count_boxes(net, [im[s] for im in images])
                rows.append([model, run, s, sum(c), mean(c), mean(n > 0 for n in c)])
    Path("results").mkdir(exist_ok=True)
    with open("results/false_alarms.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "run", "test_set", "false_detections", "per_image",
                    "share_of_images_with_any"])
        w.writerows(rows)

    print(f"\nFalse detections per image (conf >= {CONF}), mean of 3 seeds (lowest - highest)")
    print(f"{'test set':<15}" + "".join(f"{m:>22}" for m in RUNS))
    for s in SETS:
        cells = []
        for m in RUNS:
            v = [r[4] for r in rows if r[0] == m and r[2] == s]
            cells.append(f"{mean(v):.3f} ({min(v):.3f}-{max(v):.3f})")
        print(f"{s:<15}" + "".join(f"{c:>22}" for c in cells))
