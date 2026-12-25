"""Compare two fixes for the domain gap: converting the input, or training on more styles.

log:    turn raw-intensity images back into line integrals before detection (no retraining)
robust: model trained with random curves and CLAHE (train.py --style robust)
unseen: detector blur + scatter, a style that NO model was trained on
"""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from ultralytics import YOLO
from make_dataset import OUT, backgrounds, find_dataset
from robustness import write_set
from xray_sim import acquire, make_scene, to_uint8

RUNS = {"baseline": ["baseline", "none_s1", "none_s2"],
        "contrast": ["contrast", "contrast_s1", "contrast_s2"],
        "invert": ["invert", "invert_s1", "invert_s2"],
        "robust": ["robust", "robust_s1", "robust_s2"],
        "robust_noclahe": [f"robust_noclahe_s{i}" for i in range(3)],   # ablations
        "robust_noexp": [f"robust_noexp_s{i}" for i in range(3)]}
SETS = ["unprocessed", "processed", "low_dose", "intensity", "intensity_log",
        "inverted", "dose_30", "unseen"]


def intensity_to_log(img):
    """Undo exp(-p); needs to know that the image is raw intensity and its scaling."""
    return to_uint8(-np.log(np.maximum(img.astype(np.float32), 0.5) / 255), 0.0, 6.0)


def blur_and_scatter(p, rng):
    """Scatter adds a smooth haze to the intensity; the detector blurs the image."""
    primary = np.exp(-p).astype(np.float32)
    scatter = cv2.GaussianBlur(primary, (0, 0), 40)
    total = cv2.GaussianBlur(primary + 0.5 * scatter, (0, 0), 1.5) / 1.5
    return to_uint8(acquire(-np.log(total), 2000, rng), 0.0, 6.0)


def unseen_image(job):
    i, path = job                              # same scenes as make_dataset.py
    p, _ = make_scene(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), np.random.default_rng([3, i]))
    return path.stem, blur_and_scatter(p, np.random.default_rng([300, i]))


def create_sets():
    source = sorted((OUT / "images" / "test_intensity").glob("*.png"))
    write_set("test_intensity_log",
              ((f.stem, intensity_to_log(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))) for f in source))
    with ThreadPoolExecutor(4) as pool:
        write_set("test_unseen", pool.map(unseen_image, enumerate(backgrounds(find_dataset(), "test"))))


def yaml_of(s):
    return OUT / (f"{s}.yaml" if (OUT / f"{s}.yaml").exists() else f"test_{s}.yaml")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", choices=list(RUNS), default=list(RUNS))
    a.add_argument("--create", action="store_true", help="create the two new test sets first")
    args = a.parse_args()
    sys.argv = sys.argv[:1]                    # find_dataset() reads argv too
    if args.create:
        create_sets()
    for model in args.models:
        rows = []
        for run in RUNS[model]:
            net = YOLO(f"runs/{run}/weights/best.pt")
            for s in SETS:
                m = net.val(data=str(yaml_of(s)), split="test", imgsz=640, device=0,
                            workers=0, plots=False, verbose=False)
                rows.append([model, run, s, m.box.map50, m.box.map])
        with open(f"results/fixes/fixes_{model}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "run", "test_set", "map50", "map50_95"])
            w.writerows(rows)

    print("\nmAP@0.5:0.95, mean of 3 seeds (lowest - highest)")
    print(f"{'test set':<15}" + "".join(f"{m:>22}" for m in RUNS))
    table = {}
    for model in RUNS:
        path = Path(f"results/fixes/fixes_{model}.csv")
        if path.exists():
            with open(path) as f:
                for r in csv.DictReader(f):
                    table.setdefault((model, r["test_set"]), []).append(float(r["map50_95"]))
    for s in SETS:
        cells = [f"{mean(v):.3f} ({min(v):.3f}-{max(v):.3f})" if (v := table.get((m, s))) else "-"
                 for m in RUNS]
        print(f"{s:<15}" + "".join(f"{c:>22}" for c in cells))
