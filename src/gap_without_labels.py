"""Can we predict the drop in accuracy without any labels?"""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from ultralytics import YOLO

SETS = ["unprocessed", "processed", "low_dose", "intensity",
        "inverted", "dose_1000", "dose_100", "dose_30"]
MODELS = ["baseline", "contrast", "invert"]
LAYERS = {"early": 2, "deep": 9}               # YOLOv8 backbone layers


@torch.no_grad()
def features(net, folder):
    """Mean and spread of every channel, one row per image."""
    store, rows = {}, {k: [] for k in LAYERS}
    hooks = [net.model[i].register_forward_hook(
        lambda m, inp, out, k=k: store.__setitem__(k, out)) for k, i in LAYERS.items()]
    files = sorted(Path(folder).glob("*.png"))
    for s in range(0, len(files), 16):
        x = np.stack([cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files[s:s + 16]])
        x = torch.from_numpy(x).float().div(255)[:, None].repeat(1, 3, 1, 1).cuda()
        net(x)
        for k, f in store.items():
            rows[k].append(torch.cat([f.mean((2, 3)), f.std((2, 3))], 1).cpu())
    for h in hooks:
        h.remove()
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


def distance(ref, new):
    """Average shift of the features, measured in their normal spread."""
    z = (new.mean(0) - ref.mean(0)) / (ref.std(0) + 1e-6)
    return float(np.sqrt((z ** 2).mean()))


def scores(model):
    """mAP@0.5:0.95 from the earlier experiments (only used to check the idea)."""
    with open(f"results/style_tests/{model}.csv") as f:
        out = {r["style"]: float(r["map50_95"]) for r in csv.DictReader(f)}
    with open("results/robustness.csv") as f:
        out.update({r["test_set"][5:]: float(r["map50_95"])
                    for r in csv.DictReader(f) if r["model"] == model})
    return out


if __name__ == "__main__":
    table = []
    for name in MODELS:
        net = YOLO(f"runs/{name}/weights/best.pt").model.float().eval().cuda()
        ref = features(net, "data/images/val")            # familiar style, no labels used
        new = {s: features(net, f"data/images/test_{s}") for s in SETS}
        ap = scores(name)
        d = {k: [distance(ref[k], new[s][k]) for s in SETS] for k in LAYERS}
        print(f"\n{name:<14}{'mAP':>8}{'early':>8}{'deep':>8}")
        for i, s in enumerate(SETS):
            print(f"{s:<14}{ap[s]:>8.3f}{d['early'][i]:>8.2f}{d['deep'][i]:>8.2f}")
            table.append([name, s, ap[s], d["early"][i], d["deep"][i]])
        for k in LAYERS:
            rho = spearmanr(d[k], [ap[s] for s in SETS])[0]
            print(f"rank correlation, {k} distance vs mAP: {rho:.2f}")
    with open("results/gap_without_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "test_set", "map50_95", "early_distance", "deep_distance"])
        w.writerows(table)