import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from xray_sim import DOMAINS, make_scene, render

gray = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise FileNotFoundError(sys.argv[1])
p, boxes = make_scene(gray, np.random.default_rng(3))
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, d in zip(axes, DOMAINS):
    ax.imshow(render(p, d, np.random.default_rng(0)), cmap="gray", vmin=0, vmax=255)
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime"))
    ax.set_title(d)
    ax.axis("off")
plt.tight_layout()
out = Path(__file__).parents[1] / "results" / "figures" / "domains.png"
out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=120)
plt.show()
