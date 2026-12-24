"""Fast controlled check with frozen EfficientNet-B0 features + logistic regression.
Compares random file splits (leaky) with grouped splits, and tests the black-corner shortcut."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models
OUT = Path(__file__).resolve().parent
df = pd.read_csv(OUT / "grouped_split.csv"); X = np.load(OUT / "cache/images224.npy", mmap_mode="r")
y, g = df["label"].to_numpy(), df["group_id"].to_numpy()
net = models.efficientnet_b0(weights="DEFAULT").eval(); net.classifier = torch.nn.Identity(); net = net.to(memory_format=torch.channels_last)
mean, std = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def feats(crop):
    F = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = torch.from_numpy(np.array(X[i:i + 64])).permute(0, 3, 1, 2).float() / 255
            if crop: x = torch.nn.functional.interpolate(x[:, :, 36:188, 36:188], size=224, mode="bilinear", antialias=True)
            F.append(net(((x - mean) / std).to(memory_format=torch.channels_last)).numpy())
    return np.concatenate(F)
c = np.asarray(X[:, ::1])[:, [*range(8), *range(216, 224)]][:, :, [*range(8), *range(216, 224)]].astype(np.float32)
corners = np.stack([c[:, a:a + 8, b:b + 8].mean((1, 2)) for a in (0, 8) for b in (0, 8)], 1).reshape(len(X), -1)
def cv(F, grouped):
    f1, acc, rec, P = [], [], [], np.zeros(len(y), int)
    sp = (StratifiedGroupKFold if grouped else StratifiedKFold)(5, shuffle=True, random_state=42)
    for tr, te in sp.split(F, y, g):
        P[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.01)).fit(F[tr], y[tr]).predict(F[te])
        f1.append(f1_score(y[te], P[te], average="macro")); acc.append((P[te] == y[te]).mean())
    return dict(acc=float(np.mean(acc)), acc_sd=float(np.std(acc)), f1=float(np.mean(f1)), f1_sd=float(np.std(f1)), recall=recall_score(y, P, average=None).round(4).tolist())
R = {}
for name, F in (("full", feats(False)), ("centre_crop", feats(True)), ("corners_only", corners)):
    R[name] = {"random_split": cv(F, False), "grouped_split": cv(F, True)}
    print(name, json.dumps(R[name]), flush=True)
json.dump(R, open(OUT / "results/probe.json", "w"), indent=1)
