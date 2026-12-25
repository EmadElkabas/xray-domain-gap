"""Why does a model lose accuracy: missed screws or inaccurate boxes?

Every real screw goes into one group, using only detections with confidence >= 0.25:
found (IoU >= 0.5), inaccurate box (0.1 <= IoU < 0.5) or missed (IoU < 0.1).
"unprocessed" (the training style) is the reference.
"""
import csv
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from compare_fixes import RUNS
from make_dataset import OUT
from xray_sim import SIZE

CONF, FOUND, TOUCH = 0.25, 0.5, 0.1
STYLES = ["unprocessed", "unseen"]
COLUMNS = ["recall", "inaccurate", "missed", "mean_iou_found"]


def iou_matrix(a, b):
    """IoU of every box in a with every box in b; boxes are [x1, y1, x2, y2]."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def best_ious(truth, found):
    """IoU of each real screw with its own detection (one to one); 0 = no detection."""
    out = np.zeros(len(truth))
    if len(truth) and len(found):
        m = iou_matrix(truth, found)
        # first match as many screws as possible at IoU >= 0.5, then maximise the overlap
        rows, cols = linear_sum_assignment(m + 10 * (m >= FOUND), maximize=True)
        out[rows] = m[rows, cols]
    return out


def read_truth(path):
    v = np.array([[float(x) for x in r.split()[1:]] for r in path.read_text().splitlines()]) * SIZE
    return np.hstack([v[:, :2] - v[:, 2:] / 2, v[:, :2] + v[:, 2:] / 2])


def measure(net, style):
    files, ious = sorted((OUT / "images" / f"test_{style}").glob("*.png")), []
    for s in range(0, len(files), 16):
        part = files[s:s + 16]
        results = net.predict([cv2.imread(str(f)) for f in part], imgsz=640, conf=CONF,
                              device=0, verbose=False)
        for f, r in zip(part, results):
            truth = read_truth(OUT / "labels" / f"test_{style}" / f"{f.stem}.txt")
            ious.append(best_ious(truth, r.boxes.xyxy.cpu().numpy()))
    v = np.concatenate(ious)
    ok = v >= FOUND
    return [ok.mean(), ((v >= TOUCH) & ~ok).mean(), (v < TOUCH).mean(), v[ok].mean()]


if __name__ == "__main__":
    rows = []
    for model, runs in RUNS.items():
        for run in runs:
            net = YOLO(f"runs/{run}/weights/best.pt")
            for s in STYLES:
                rows.append([model, run, s, *map(float, measure(net, s))])
    with open("results/recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "run", "test_set", *COLUMNS])
        w.writerows(rows)
    for s in STYLES:
        print(f"\n{s}, confidence >= {CONF}, mean of 3 seeds (lowest - highest)")
        print(f"{'model':<16}" + "".join(f"{c:>22}" for c in COLUMNS))
        for m in RUNS:
            v = np.array([r[3:] for r in rows if r[0] == m and r[2] == s])
            print(f"{m:<16}" + "".join(
                f"{f'{c.mean():.3f} ({c.min():.3f}-{c.max():.3f})':>22}" for c in v.T))
