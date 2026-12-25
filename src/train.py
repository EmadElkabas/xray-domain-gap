import argparse
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


def random_style(x, invert):
    """Randomly change the look of each training image. x: (B, 3, H, W) in 0..1."""
    def u(low, high):                          # one random number per image
        return torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(low, high)

    y = x.clamp(1e-4, 1) ** torch.exp(u(math.log(0.5), math.log(2.0)))      # gamma
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    y = (y - mean) * u(0.5, 1.8) + mean + u(-0.2, 0.2)                      # contrast, brightness
    y = y + torch.randn_like(y[:, :1]) * u(0.0, 0.08)                       # noise
    y = y.clamp(0, 1)
    if invert:
        y = torch.where(u(0, 1) < 0.3, 1 - y, y)
    return torch.where(u(0, 1) < 0.8, y, x)    # 20% stay unchanged


def random_curve(x, use_exp=True, use_clahe=True):
    """Physics-based styles: negative, raw intensity exp(-kx), or local contrast (CLAHE).

    Switching one off leaves those images unchanged; the others keep their probability."""
    out = x.clone()
    for i in range(len(x)):
        r = np.random.rand()
        if r < 0.15:                                       # linear negative
            out[i] = 1 - x[i]
        elif r < 0.35 and use_exp:                         # before the log, unknown scaling
            out[i] = torch.exp(-np.random.uniform(2.0, 8.0) * x[i])
        elif 0.35 <= r < 0.65 and use_clahe:               # vendor-like processing
            n = int(np.random.randint(4, 13))
            clahe = cv2.createCLAHE(np.random.uniform(1.0, 6.0), (n, n))
            gray = (x[i, 0] * 255).byte().cpu().numpy()
            out[i] = torch.from_numpy(clahe.apply(gray)).to(x.device).float() / 255
    return out


class StyleTrainer(DetectionTrainer):
    invert = False
    curves = False
    use_exp = True
    use_clahe = True

    def preprocess_batch(self, batch):         # used for training images only
        batch = super().preprocess_batch(batch)
        if self.curves:
            batch["img"] = random_curve(batch["img"], self.use_exp, self.use_clahe)
        batch["img"] = random_style(batch["img"], self.invert)
        return batch


if __name__ == "__main__":                     # needed on Windows
    a = argparse.ArgumentParser()
    a.add_argument("--style", choices=["none", "contrast", "invert", "robust",
                                       "robust_noclahe", "robust_noexp"], default="none")
    a.add_argument("--name", default=None)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    StyleTrainer.invert = args.style == "invert"
    StyleTrainer.curves = args.style.startswith("robust")
    StyleTrainer.use_exp = args.style != "robust_noexp"
    StyleTrainer.use_clahe = args.style != "robust_noclahe"
    name = args.name or ("baseline" if args.style == "none" else args.style)
    YOLO("yolov8n.pt").train(
        trainer=None if args.style == "none" else StyleTrainer,
        data="data/unprocessed.yaml", imgsz=640, epochs=args.epochs,
        batch=args.batch, seed=args.seed, device=0, workers=4,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        project=str(Path("runs").resolve()), name=name, exist_ok=True)
