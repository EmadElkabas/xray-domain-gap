import os
import shutil
from pathlib import Path

os.environ["KAGGLEHUB_CACHE"] = r"E:\kaggle_data"      
import kagglehub

root = Path(kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia"))
images = sorted(p for p in root.rglob("*.jpeg")
                if p.parent.name == "NORMAL" and "__MACOSX" not in p.parts)
print("Dataset folder:", root)
print("NORMAL images found:", len(images))
sample = Path(__file__).parents[1] / "data" / "sample.jpeg"
sample.parent.mkdir(exist_ok=True)
shutil.copy(images[0], sample)
print("Saved", sample)