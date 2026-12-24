"""Install the leak-free split and the retrained models for the notebooks and the backend.

The first run copies the original files to Original_Split folders. Later runs never change those copies."""
import csv, json, shutil
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; KEYS = ("resnet50", "efficientnet", "densenet")

def keep(src, folder):
    dst = ROOT / folder / src.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); assert dst.read_bytes() == src.read_bytes(); print("kept", dst.relative_to(ROOT))

for f in ("dataset_metadata", "train_split", "val_split", "test_split"): keep(ROOT / f"Datasets/{f}.csv", "Datasets/Original_Split")
for k in KEYS:
    for f in (f"best_{k}.pth", f"history_{k}.json", f"predictions_{k}.npz"): keep(ROOT / "Models" / f, "Models/Original_Split")
for d in ("02_ResNet50", "03_EfficientNet", "04_DenseNet", "05_Benchmarking", "06_Ensemble_Pipeline"):
    for f in sorted((ROOT / "Figures" / d).glob("*.png")): keep(f, f"Figures/Original_Split/{d}")
keep(ROOT / "Figures/01_EDA/08_dataset_split_proportions.png", "Figures/Original_Split/01_EDA")

g = pd.read_csv(OUT / "grouped_split.csv"); g["filename"] = g.filepath.str.rsplit("/", n=1).str[1]; cols = ["filepath", "filename", "class_name", "label", "split"]
def save(d, name): d[cols].astype(str).to_csv(ROOT / f"Datasets/{name}.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)
save(g, "dataset_metadata")
for s in ("train", "val", "test"): save(g[g.split == s], f"{s}_split")
y = g[g.split == "test"].label.to_numpy()
for k in KEYS:
    z = np.load(OUT / f"results/pred_{k}_test.npz"); assert (z["y_true"] == y).all()
    np.savez(ROOT / f"Models/predictions_{k}.npz", y_true=z["y_true"].astype("int64"), y_prob=z["y_prob"].astype("float32"))
    shutil.copy2(OUT / f"checkpoints/best_{k}_grouped.pth", ROOT / f"Models/best_{k}.pth"); json.dump(json.load(open(OUT / f"results/history_{k}.json")), open(ROOT / f"Models/history_{k}.json", "w"), indent=4)
print("installed", g.split.value_counts().to_dict())
