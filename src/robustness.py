"""Test the trained models on inverted images and at decreasing X-ray dose."""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from make_dataset import OUT, backgrounds, find_dataset
from xray_sim import acquire, make_scene, to_uint8

DOSES = [20000, 1000, 300, 100, 30]            # photons per pixel without a patient
MODELS = ["baseline", "contrast", "invert"]


def write_set(name, images):
    """Save images as a new test set; the scenes and labels stay the same."""
    img_dir, lab_dir = OUT / "images" / name, OUT / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUT / "labels" / "test_unprocessed", lab_dir, dirs_exist_ok=True)
    for stem, img in images:
        cv2.imwrite(str(img_dir / f"{stem}.png"), img)
    (OUT / f"{name}.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"test: images/{name}\nnames:\n  0: screw\n")


if __name__ == "__main__":
    source = sorted((OUT / "images" / "test_unprocessed").glob("*.png"))
    write_set("test_inverted",
              ((p.stem, 255 - cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in source))

    files, scenes = backgrounds(find_dataset(), "test"), []
    for i, path in enumerate(files):           # same seeds as make_dataset.py
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        scenes.append((path.stem, make_scene(gray, np.random.default_rng([3, i]))[0]))
    for n in DOSES:
        write_set(f"test_dose_{n}",
                  ((stem, to_uint8(acquire(p, n, np.random.default_rng([200, i])), 0.0, 6.0))
                   for i, (stem, p) in enumerate(scenes)))
        print("created dose", n, flush=True)

    sets = ["test_inverted"] + [f"test_dose_{n}" for n in DOSES]
    rows = []
    for name in MODELS:
        model = YOLO(f"runs/{name}/weights/best.pt")
        for s in sets:
            m = model.val(data=str(OUT / f"{s}.yaml"), split="test", imgsz=640, device=0,
                          workers=2, plots=False, verbose=False)
            rows.append([name, s, m.box.map50, m.box.map])

    print(f"\n{'mAP@0.5:0.95':<14}" + "".join(f"{s[5:]:>12}" for s in sets))
    for name in MODELS:
        print(f"{name:<14}" + "".join(f"{r[3]:>12.3f}" for r in rows if r[0] == name))
    with open("results/robustness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "test_set", "map50", "map50_95"])
        w.writerows(rows)