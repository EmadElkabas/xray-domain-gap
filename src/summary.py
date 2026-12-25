import csv
from pathlib import Path
from statistics import mean
from xray_sim import DOMAINS

RUNS = {"baseline": ["baseline", "none_s1", "none_s2"],
        "contrast": ["contrast", "contrast_s1", "contrast_s2"],
        "invert": ["invert", "invert_s1", "invert_s2"]}


def load(name):
    with open(Path("results/style_tests") / f"{name}.csv") as f:
        return {r["style"]: float(r["map50_95"]) for r in csv.DictReader(f)}


print("mAP@0.5:0.95, mean of 3 seeds (lowest - highest)")
print(f"{'model':<10}" + "".join(f"{d:>24}" for d in DOMAINS))
for model, names in RUNS.items():
    runs = [load(n) for n in names]
    cells = []
    for d in DOMAINS:
        v = [r[d] for r in runs]
        cells.append(f"{mean(v):.3f} ({min(v):.3f}-{max(v):.3f})")
    print(f"{model:<10}" + "".join(f"{c:>24}" for c in cells))