import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from xray_sim import DOMAINS, SIZE, make_scene, render

OUT = Path("data")
TRAIN_DOMAIN = "unprocessed"


def find_dataset():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    os.environ["KAGGLEHUB_CACHE"] = r"E:\kaggle_data"
    import kagglehub
    return Path(kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia"))


def backgrounds(root, folder):
    """Healthy chest X-rays of one Kaggle folder, without duplicate copies."""
    files = {p.name: p for p in root.rglob("*.jpeg")
             if p.parent.name == "NORMAL" and p.parent.parent.name == folder
             and "__MACOSX" not in p.parts}
    return [files[name] for name in sorted(files)]


def patient_id(path):
    """IM-0115-0001.jpeg -> IM-0115, so one patient stays in one split."""
    return re.match(r"(?:NORMAL2-)?(IM-\d+)", path.name).group(1)


def save(split, stem, img, boxes):
    for kind in ("images", "labels"):
        (OUT / kind / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "images" / split / f"{stem}.png"), img)
    lines = [f"0 {(x1 + x2) / 2 / SIZE:.6f} {(y1 + y2) / 2 / SIZE:.6f} "
             f"{(x2 - x1) / SIZE:.6f} {(y2 - y1) / SIZE:.6f}" for x1, y1, x2, y2 in boxes]
    (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))


def build(files, split, domains, seed):
    for i, path in enumerate(files):
        rng = np.random.default_rng([seed, i])
        p, boxes = make_scene(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), rng)
        for d in domains:                              # same scene, different style
            save(f"{split}_{d}" if split == "test" else split, path.stem,
                 render(p, d, np.random.default_rng([seed + 100, i])), boxes)
        if (i + 1) % 200 == 0:
            print(f"  {split}: {i + 1}/{len(files)}", flush=True)
    print(f"{split}: {len(files)} scenes x {len(domains)} style(s)")


if __name__ == "__main__":
    root = find_dataset()
    files, test = backgrounds(root, "train"), backgrounds(root, "test")
    if not files or not test:
        raise SystemExit(f"No NORMAL images found in {root}")
    test_ids = {patient_id(f) for f in test}
    files = [f for f in files if patient_id(f) not in test_ids]
    ids = sorted({patient_id(f) for f in files})
    np.random.default_rng(0).shuffle(ids)
    val_ids = set(ids[:max(1, len(ids) // 10)])

    if OUT.exists():
        shutil.rmtree(OUT)
    build([f for f in files if patient_id(f) not in val_ids], "train", [TRAIN_DOMAIN], 1)
    build([f for f in files if patient_id(f) in val_ids], "val", [TRAIN_DOMAIN], 2)
    build(test, "test", DOMAINS, 3)
    for d in DOMAINS:
        (OUT / f"{d}.yaml").write_text(
            f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
            f"test: images/test_{d}\nnames:\n  0: screw\n")
    print("Done:", OUT.resolve())