"""Each model's weakest test set: lowest mean mAP@0.5:0.95 over all 8 test sets."""
import csv
from pathlib import Path
from statistics import mean

rows = []
for path in Path("results/fixes").glob("fixes_*.csv"):
    sets = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            sets.setdefault(r["test_set"], []).append(float(r["map50_95"]))
    worst = min(sets, key=lambda s: mean(sets[s]))
    v = sets[worst]
    rows.append([path.stem[len("fixes_"):], worst, mean(v), min(v), max(v)])
rows.sort(key=lambda r: -r[2])

print(f"{'model':<16}{'weakest test set':<18}{'mean mAP':>9}{'lowest':>9}{'highest':>9}")
for m, s, *v in rows:
    print(f"{m:<16}{s:<18}" + "".join(f"{x:>9.3f}" for x in v))
with open("results/worst_case.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "weakest_test_set", "mean_map50_95", "lowest_seed", "highest_seed"])
    w.writerows(rows)
