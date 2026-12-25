import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
from xray_sim import DOMAINS, SIZE

MODELS = ["baseline", "contrast", "invert"]
labels = sorted(Path("data/labels/test_unprocessed").glob("*.txt"))
label = next(p for p in labels if len(p.read_text().splitlines()) >= 3)   # not hand-picked
truth = [[float(v) * SIZE for v in r.split()[1:]] for r in label.read_text().splitlines()]

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for row, name in zip(axes, MODELS):
    model = YOLO(f"runs/{name}/weights/best.pt")
    for ax, d in zip(row, DOMAINS):
        img = cv2.imread(f"data/images/test_{d}/{label.stem}.png")
        found = model.predict(img, imgsz=640, conf=0.25, verbose=False)[0].boxes
        ax.imshow(img)
        for x, y, w, h in truth:
            ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec="lime", lw=2))
        for x1, y1, x2, y2 in found.xyxy.cpu().numpy():
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="red", ls="--", lw=2))
        ax.set_title(f"{name} | {d}: {len(found)} found, {len(truth)} real")
        ax.axis("off")
plt.tight_layout()
plt.savefig("results/figures/detections.png", dpi=120)
plt.show()