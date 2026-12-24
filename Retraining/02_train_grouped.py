"""Retrain one model on the leak-free split with the original notebook recipe (CPU friendly, resumable).

usage: python 02_train_grouped.py resnet50|efficientnet|densenet [--epochs N] [--patience N] [--bench]
"""
import argparse, ctypes, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

OUT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--patience", type=int, default=5)
ap.add_argument("--stage1", type=int, default=8)
ap.add_argument("--bench", action="store_true")
a = ap.parse_args()
random.seed(42); np.random.seed(42); torch.manual_seed(42)
torch.set_num_threads(2)            # leave the laptop usable while training
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below-normal priority

df = pd.read_csv(OUT / "grouped_split.csv")
images = np.load(OUT / "cache/images224.npy", mmap_mode="r")
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.2), T.RandomRotation(15),
                      T.ColorJitter(0.15, 0.15, 0.15), T.ToTensor(), norm])
eval_tf = T.Compose([T.ToTensor(), norm])

class Ear(Dataset):
    def __init__(self, split, tf):
        self.idx = np.where(df["split"] == split)[0]; self.tf = tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        return self.tf(Image.fromarray(np.array(images[j]))), int(df["label"][j])

loaders = {"train": DataLoader(Ear("train", train_tf), 32, shuffle=True),
           "val": DataLoader(Ear("val", eval_tf), 32), "test": DataLoader(Ear("test", eval_tf), 32)}

def build(name):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 5))
    elif name == "efficientnet":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(0.3, inplace=True), nn.Linear(m.classifier[1].in_features, 5))
    else:
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(0.35), nn.Linear(m.classifier.in_features, 5))
    return m.to(memory_format=torch.channels_last)

model = build(a.model)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)

def optim_for(epoch):
    """Same optimisers and schedules as the notebooks."""
    O, S = torch.optim.AdamW, torch.optim.lr_scheduler
    if a.model == "resnet50":
        o = O(model.parameters(), lr=1e-4, weight_decay=1e-2)
        return o, S.CosineAnnealingLR(o, T_max=25, eta_min=1e-6)
    if a.model == "densenet":
        o = O(model.parameters(), lr=1e-4, weight_decay=1e-2)
        return o, S.StepLR(o, step_size=8, gamma=0.5)
    frozen = epoch <= a.stage1
    for p in model.features.parameters():
        p.requires_grad = not frozen
    if frozen:
        o = O(model.classifier.parameters(), lr=1e-3, weight_decay=1e-2)
        return o, S.CosineAnnealingWarmRestarts(o, T_0=5)
    o = O([{"params": model.features.parameters(), "lr": 5e-5}, {"params": model.classifier.parameters(), "lr": 2e-4}], weight_decay=1e-2)
    return o, S.CosineAnnealingWarmRestarts(o, T_0=6)

def evaluate(loader):
    model.eval(); P, Y, L = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            z = model(x.to(memory_format=torch.channels_last))
            L += crit(z, y).item() * len(y); P.append(z.softmax(1).numpy()); Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    return L / len(Y), P, Y

if a.bench:
    opt, _ = optim_for(99); model.train(); it = iter(loaders["train"]); t = []
    for k in range(3):
        x, y = next(it); s = time.time()
        opt.zero_grad(); crit(model(x.to(memory_format=torch.channels_last)), y).backward(); opt.step(); t.append(time.time() - s)
    print(f"{a.model}: {t[-1]:.1f}s per 32-image step -> {t[-1] * len(loaders['train']) / 60:.1f} min per epoch"); raise SystemExit

ck, st = OUT / f"checkpoints/best_{a.model}_grouped.pth", OUT / f"checkpoints/state_{a.model}.pt"
keys = ["train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "lr", "minutes"]
hist, best, bad, start = {k: [] for k in keys}, 0.0, 0, 1
opt, sch = optim_for(1)
if st.exists():
    s = torch.load(st, weights_only=False)
    start, hist, best, bad = s["epoch"] + 1, s["hist"], s["best"], s["bad"]
    opt, sch = optim_for(s["epoch"]); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
for ep in range(start, a.epochs + 1):
    if a.model == "efficientnet" and ep == a.stage1 + 1:
        opt, sch = optim_for(ep); bad = 0
    if bad >= a.patience: break
    t0 = time.time(); model.train(); L = C = N = 0
    for x, y in loaders["train"]:
        opt.zero_grad(); z = model(x.to(memory_format=torch.channels_last)); l = crit(z, y); l.backward(); opt.step()
        L += l.item() * len(y); C += (z.argmax(1) == y).sum().item(); N += len(y)
    lr = opt.param_groups[0]["lr"]; sch.step()
    vl, P, Y = evaluate(loaders["val"]); f1 = f1_score(Y, P.argmax(1), average="macro")
    for k, v in zip(keys, [L / N, vl, C / N, float((P.argmax(1) == Y).mean()), float(f1), lr, (time.time() - t0) / 60]): hist[k].append(v)
    if f1 > best + 1e-4: best, bad = f1, 0; torch.save(model.state_dict(), ck)
    elif not (a.model == "efficientnet" and ep <= a.stage1): bad += 1
    torch.save(dict(epoch=ep, hist=hist, best=best, bad=bad, model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict()), st)
    json.dump(hist, open(OUT / f"results/history_{a.model}.json", "w"), indent=1)
    print(f"{a.model} ep {ep}: loss {L/N:.3f} acc {C/N:.3f} | val loss {vl:.3f} acc {hist['val_acc'][-1]:.3f} f1 {f1:.3f} | {hist['minutes'][-1]:.1f} min", flush=True)

model.load_state_dict(torch.load(ck, weights_only=True))
for split in ("val", "test"):
    _, P, Y = evaluate(loaders[split])
    np.savez(OUT / f"results/pred_{a.model}_{split}.npz", y_prob=P, y_true=Y, row=np.where(df["split"] == split)[0])
    print(f"{a.model} {split}: acc {(P.argmax(1) == Y).mean():.4f} macro-F1 {f1_score(Y, P.argmax(1), average='macro'):.4f}", flush=True)
