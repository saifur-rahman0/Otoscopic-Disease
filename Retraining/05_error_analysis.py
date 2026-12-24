"""Where the ensemble fails, whether the models differ, and how much of each Grad-CAM heatmap lies in the image corners."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models
torch.set_num_threads(2); OUT = Path(__file__).resolve().parent; W = dict(efficientnet=.30, densenet=.20, resnet50=.15); CLS = ["AOM", "Cerumen", "COM", "Myringosclerosis", "Normal"]
d = pd.read_csv(OUT / "grouped_split.csv"); P = {}; R = {}
for m in W: z = np.load(OUT / f"results/pred_{m}_test.npz"); P[m], y, row = z["y_prob"].astype(float), z["y_true"], z["row"]
P["ensemble"] = sum(W[m] * P[m] for m in W) / sum(W.values()); g, o = d.group_id.to_numpy()[row], d.original_id.to_numpy()[row]; ok = {m: p.argmax(1) == y for m, p in P.items()}
byc = [[np.where(g == k)[0] for k in np.unique(g[y == c])] for c in range(5)]; rng = np.random.default_rng(0); D = {m: [] for m in W}
for _ in range(4000):                      # paired bootstrap over groups of similar images
    i = np.concatenate([b[k] for b in byc for k in rng.integers(0, len(b), len(b))]); [D[m].append(ok["ensemble"][i].mean() - ok[m][i].mean()) for m in W]
R["ensemble_minus"] = {m: [float(ok["ensemble"].mean() - ok[m].mean()), *np.percentile(D[m], [2.5, 97.5]).tolist()] for m in W}
w = ~ok["ensemble"]; R["wrong"] = dict(files=int(w.sum()), photos=len(set(o[w])), groups=len(set(g[w])), test_groups=len(set(g)))
net = models.densenet121(); net.classifier = nn.Sequential(nn.Dropout(.35), nn.Linear(net.classifier.in_features, 5)); net.load_state_dict(torch.load(OUT / "checkpoints/best_densenet_grouped.pth", weights_only=True)); net.eval()
for mod in net.modules():
    if hasattr(mod, "inplace"): mod.inplace = False
X = np.load(OUT / "cache/images224.npy", mmap_mode="r"); st = {}; lay = net.features.denseblock4
lay.register_forward_hook(lambda m, i, o: st.__setitem__("a", o.detach())); lay.register_full_backward_hook(lambda m, i, o: st.__setitem__("g", o[0].detach()))
first = [np.where(o == k)[0][0] for k in np.unique(o)]; S = {c: [] for c in range(5)}; M = torch.zeros(224, 224, dtype=bool)
for a in (slice(0, 40), slice(184, 224)):
    for b in (slice(0, 40), slice(184, 224)): M[a, b] = True     # four 40 x 40 corners, 12.8% of the image
for i in first:
    t = (torch.from_numpy(np.array(X[row[i]])).permute(2, 0, 1)[None].float() / 255 - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    net.zero_grad(); q = net(t.requires_grad_()); q[0, int(q.argmax())].backward(); c = torch.relu((st["g"].mean((2, 3), keepdim=True) * st["a"]).sum(1, keepdim=True)); c = nn.functional.interpolate(c, size=(224, 224), mode="bilinear")[0, 0]; S[int(y[i])].append(float(c[M].sum() / c.sum()))
R["corner_area"] = float(M.float().mean()); R["corner_share"] = {CLS[c]: dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)), n=len(v)) for c, v in S.items()}
json.dump(R, open(OUT / "results/error_analysis.json", "w"), indent=1); print(json.dumps(R, indent=1))
