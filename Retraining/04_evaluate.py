"""Metrics, group-bootstrap intervals and figures for the leak-free split.  usage: python 04_evaluate.py [figure_dir]"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
CLS = ["Acute Otitis Media", "Cerumen Impaction", "Chronic Otitis Media", "Myringosclerosis", "Normal"]
SHORT = ["AOM", "Cerumen", "COM", "Myringo.", "Normal"]
NAMES = {"resnet50": "ResNet-50", "efficientnet": "EfficientNet-B0", "densenet": "DenseNet-121", "ensemble": "Ensemble"}
W = {"efficientnet": 0.30, "densenet": 0.20, "resnet50": 0.15}
BLUE, ORANGE, AQUA, INK, MUTE = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b9bec6", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e8ec", "grid.linewidth": 0.7})
df = pd.read_csv(OUT / "grouped_split.csv")

def ece(P, y, bins=10):
    c, ok = P.max(1), P.argmax(1) == y; b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(ok[b == k].mean() - c[b == k].mean()) for k in range(bins) if (b == k).any()))
def f1_fast(p, y):
    C = np.bincount(y * 5 + p, minlength=25).reshape(5, 5); d = C.sum(0) + C.sum(1); return float(np.mean(2 * np.diag(C)[d > 0] / d[d > 0]))
def metrics(P, y, group=None, orig=None):
    p = P.argmax(1); pr, rc, f, n = precision_recall_fscore_support(y, p, labels=range(5), zero_division=0); C = confusion_matrix(y, p, labels=range(5))
    H = -(P * np.log2(np.clip(P, 1e-12, 1))).sum(1); spec = [(C.sum() - C[k].sum() - C[:, k].sum() + C[k, k]) / (C.sum() - C[k].sum()) for k in range(5)]
    r = dict(acc=float((p == y).mean()), precision=float(pr.mean()), recall=float(rc.mean()), f1=float(f.mean()), auc=float(roc_auc_score(y, P, multi_class="ovr", average="macro")), ece=ece(P, y), conf=float(P.max(1).mean()),
             per_class=dict(precision=pr.tolist(), recall=rc.tolist(), f1=f.tolist(), spec=spec, n=n.tolist()), cm=C.tolist(), H_ok=float(H[p == y].mean()), H_bad=float(H[p != y].mean()) if (p != y).any() else None)
    for lab, m in (("high", H < .35), ("moderate", (H >= .35) & (H < .85)), ("low", H >= .85)): r["cert_" + lab] = [int(m.sum()), float((p[m] == y[m]).mean()) if m.any() else None]
    if group is not None:
        rng = np.random.default_rng(0); byc = {c: [np.where(group == g)[0] for g in np.unique(group[y == c])] for c in range(5)}; A, F = [], []
        for _ in range(2000):
            i = np.concatenate([gs[k] for gs in byc.values() for k in rng.integers(0, len(gs), len(gs))]); A.append((p[i] == y[i]).mean()); F.append(f1_fast(p[i], y[i]))
        r["acc_ci"], r["f1_ci"] = np.percentile(A, [2.5, 97.5]).tolist(), np.percentile(F, [2.5, 97.5]).tolist()
        q = pd.DataFrame(P).groupby(orig).mean(); yy = pd.Series(y).groupby(orig).first(); r["photo_acc"] = float((q.values.argmax(1) == yy.values).mean()); r["photos"] = len(q)
    return r

R = {"new": {}, "old": {}}; probs = {}
have = [m for m in ("resnet50", "efficientnet", "densenet") if (OUT / f"results/pred_{m}_test.npz").exists()]
for m in have:
    z = np.load(OUT / f"results/pred_{m}_test.npz"); probs[m], y, row = z["y_prob"].astype(float), z["y_true"], z["row"]
probs["ensemble"] = sum(W[m] * probs[m] for m in have) / sum(W[m] for m in have)
G, O = df["group_id"].to_numpy()[row], df["original_id"].to_numpy()[row]
for m, P in probs.items(): R["new"][m] = metrics(P, y, G, O)
old = {}
for m in W:
    z = np.load(ROOT / f"Models/Original_Split/predictions_{m}.npz", allow_pickle=True); k = {a.lower(): a for a in z.files}
    P = z[next(k[a] for a in k if "prob" in a and "val" not in a)].astype(float); yo = z[next(k[a] for a in k if "true" in a and "val" not in a)].astype(int); old[m] = P
old["ensemble"] = sum(W[m] * old[m] for m in W) / sum(W.values())
for m, P in old.items(): R["old"][m] = metrics(P, yo)
R["hist"] = {m: json.load(open(OUT / f"results/history_{m}.json")) for m in have}
json.dump(R, open(OUT / "results/final_metrics.json", "w"), indent=1)
for s in ("old", "new"):
    for m, r in R[s].items(): print(s, m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("acc", "acc_ci", "f1", "f1_ci", "auc", "ece", "photo_acc", "cert_high", "cert_moderate", "cert_low")}, "\n   recall", np.round(r["per_class"]["recall"], 3).tolist())
print("ensemble cm", R["new"]["ensemble"]["cm"])
sv = lambda f, n: (f.savefig(FIG / f"{n}.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.05), plt.close(f))

f, ax = plt.subplots(1, len(have), figsize=(6.4, 2.5), sharey=True, squeeze=False)
for a, m in zip(ax[0], have):
    h = R["hist"][m]; x = range(1, len(h["val_acc"]) + 1); a.plot(x, np.array(h["train_acc"]) * 100, color=BLUE, lw=2, label="Training"); a.plot(x, np.array(h["val_acc"]) * 100, color=ORANGE, lw=2, label="Validation"); a.set_title(NAMES[m], fontsize=11); a.set_xlabel("Epoch"); a.set_xticks(list(x)[::2])
ax[0][0].set_ylabel("Accuracy (%)"); hh, ll = ax[0][0].get_legend_handles_labels(); f.legend(hh, ll, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.19)); sv(f, "r_curves")

ks = [k for k in NAMES if k in R["new"]]; f, a = plt.subplots(figsize=(6.0, 3.0)); x = np.arange(len(ks))
for d, s, c, l in ((-.19, "old", BLUE, "Original split (copies in training set)"), (.19, "new", ORANGE, "Leak-free split")):
    v = [R[s][k]["acc"] * 100 for k in ks]; e = None
    if s == "new": e = np.array([[R[s][k]["acc"] - R[s][k]["acc_ci"][0], R[s][k]["acc_ci"][1] - R[s][k]["acc"]] for k in ks]).T * 100
    a.bar(x + d, v, .35, color=c, label=l, yerr=e, ecolor=INK, capsize=3, error_kw=dict(lw=1))
    for i, q in enumerate(v): a.text(i + d, (q if e is None else q + e[1][i]) + 1.8, f"{q:.1f}", ha="center", fontsize=10)
a.set_xticks(x, [NAMES[k] for k in ks]); a.set_ylim(0, 112); a.set_yticks(range(0, 101, 20)); a.set_ylabel("Test accuracy (%)"); a.grid(axis="x", visible=False); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2); sv(f, "r_compare")

cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9cc4f3", "#1657a6"]); f, ax = plt.subplots(2, 2, figsize=(6.2, 6.0))
for a, k in zip(ax.flat, ks):
    C = np.array(R["new"][k]["cm"]); a.imshow(C / C.sum(1, keepdims=True), cmap=cm, vmin=0, vmax=1); a.grid(False); a.set_title(NAMES[k], fontsize=11)
    for i in range(5):
        for j in range(5): a.text(j, i, C[i, j], ha="center", va="center", fontsize=10, color="white" if C[i, j] / C[i].sum() > .6 else INK)
    a.set_xticks(range(5), SHORT, rotation=35, ha="right", fontsize=9); a.set_yticks(range(5), SHORT, fontsize=9); a.set_xlabel("Predicted"); a.set_ylabel("True"); [s.set_visible(False) for s in a.spines.values()]
f.tight_layout(); sv(f, "r_cm")

f, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.8)); P = probs["ensemble"]; c, ok = P.max(1), P.argmax(1) == y; bi = np.minimum((c * 10).astype(int), 9); q = [k for k in range(10) if (bi == k).sum() >= 5]
a.plot([0, 100], [0, 100], ls="--", color=MUTE, lw=1); a.plot([c[bi == k].mean() * 100 for k in q], [ok[bi == k].mean() * 100 for k in q], "o-", color=BLUE, lw=2, ms=6); a.set_xlim(30, 100); a.set_ylim(0, 103); a.set_xlabel("Mean confidence (%)"); a.set_ylabel("Accuracy (%)")
H = -(P * np.log2(np.clip(P, 1e-12, 1))).sum(1); bn = np.arange(0, 2.41, .2); b.hist([H[ok], H[~ok]], bins=bn, stacked=True, color=[BLUE, ORANGE], label=["Correct", "Wrong"], edgecolor="white", lw=1)
for t in (.35, .85): b.axvline(t, color=INK, lw=1, ls=":")
b.set_xlabel("Entropy (bits)"); b.set_ylabel("Test images"); b.legend(frameon=False); f.tight_layout(); sv(f, "r_calib")

pb = json.load(open(OUT / "results/probe.json")); f, a = plt.subplots(figsize=(6.0, 2.9)); x = np.arange(3); L = ["Whole image", "Central part only", "Four corners only"]
for d, s, c, l in ((-.19, "random_split", BLUE, "Random file split"), (.19, "grouped_split", ORANGE, "Leak-free split")):
    v = [pb[k][s]["acc"] * 100 for k in pb]; a.bar(x + d, v, .35, color=c, label=l); [a.text(i + d, q + 1, f"{q:.1f}", ha="center", fontsize=10) for i, q in enumerate(v)]
a.axhline(20, color=MUTE, lw=1, ls="--"); a.set_xlim(-.55, 2.85); a.text(2.83, 21.5, "chance", fontsize=9, color=MUTE, ha="right"); a.set_xticks(x, L); a.set_ylim(0, 108); a.set_ylabel("Accuracy (%)"); a.grid(axis="x", visible=False); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2); sv(f, "r_probe")

snr, clip = [25, 20, 15, 10, 5, 0], [90.6, 69.8, 44.8, 20.7, 5.4, 0.6]; f, a = plt.subplots(figsize=(5.4, 2.5)); a.bar(range(6), clip, .55, color=BLUE); [a.text(i, q + 1.5, f"{q}", ha="center", fontsize=10) for i, q in enumerate(clip)]; a.set_xticks(range(6), [f"{s}" for s in snr]); a.set_ylim(0, 102); a.set_xlabel("Signal-to-noise ratio of the sentence (dB)"); a.set_ylabel("Clipped samples (%)"); a.grid(axis="x", visible=False); sv(f, "r_clip")

if "densenet" in have and "--nocam" not in sys.argv:
    import torch, torch.nn as nn; from torchvision import models; torch.set_num_threads(2)
    net = models.densenet121(); net.classifier = nn.Sequential(nn.Dropout(.35), nn.Linear(net.classifier.in_features, 5)); net.load_state_dict(torch.load(OUT / "checkpoints/best_densenet_grouped.pth", weights_only=True)); net.eval()
    for mod in net.modules():
        if hasattr(mod, "inplace"): mod.inplace = False
    X = np.load(OUT / "cache/images224.npy", mmap_mode="r"); st = {}; lay = net.features.denseblock4; lay.register_forward_hook(lambda m, i, o: st.__setitem__("a", o.detach())); lay.register_full_backward_hook(lambda m, i, o: st.__setitem__("g", o[0].detach()))
    f, ax = plt.subplots(2, 5, figsize=(6.4, 2.75)); p = probs["densenet"].argmax(1); pick = []
    for k in range(5):
        i = np.where((y == k) & (p == k))[0]; i = i[len(i) // 2] if len(i) else np.where(y == k)[0][0]; im = np.array(X[row[i]]); pick.append(df["filepath"][row[i]])
        t = (torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255 - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        net.zero_grad(); net(t.requires_grad_())[0, int(p[i])].backward(); c = torch.relu((st["g"].mean((2, 3), keepdim=True) * st["a"]).sum(1, keepdim=True)); c = torch.nn.functional.interpolate(c, size=(224, 224), mode="bilinear")[0, 0].numpy(); c = (c - c.min()) / (np.ptp(c) + 1e-9)
        for r, v in enumerate((im, (.45 * plt.get_cmap("jet")(c)[..., :3] * 255 + .55 * im).astype(np.uint8))): ax[r, k].imshow(v); ax[r, k].axis("off")
        ax[0, k].set_title(["Acute Otitis\nMedia", "Cerumen\nImpaction", "Chronic Otitis\nMedia", "Myringo-\nsclerosis", "Normal"][k], fontsize=10)
    f.subplots_adjust(wspace=.05, hspace=.05); sv(f, "r_cam"); print("cam images", pick)
