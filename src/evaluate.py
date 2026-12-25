"""Test one trained model on all four image styles."""
import argparse
import csv
from pathlib import Path
from ultralytics import YOLO
from xray_sim import DOMAINS

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="baseline")
    args = a.parse_args()
    model, rows = YOLO(f"runs/{args.name}/weights/best.pt"), []
    for d in DOMAINS:
        m = model.val(data=f"data/{d}.yaml", split="test", imgsz=640, device=0,
                      workers=2, plots=False, verbose=False)
        rows.append([args.name, d, m.box.map50, m.box.map])
    print(f"\n{'model':<12}{'style':<14}{'mAP@0.5':>9}{'mAP@0.5:0.95':>14}")
    for n, d, m50, m5095 in rows:
        print(f"{n:<12}{d:<14}{m50:>9.3f}{m5095:>14.3f}")
    Path("results/style_tests").mkdir(parents=True, exist_ok=True)
    with open(f"results/style_tests/{args.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "style", "map50", "map50_95"])
        w.writerows(rows)