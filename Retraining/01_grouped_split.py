"""Build a leak-free split: every rotated/flipped copy of an image stays in one subset."""
import collections, csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
THRESH = 0.95      # correlation above which two files count as the same source image
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}

rows = list(csv.DictReader(open(ROOT / "Datasets/dataset_metadata.csv", encoding="utf-8-sig")))

def load(r):
    im = Image.open(ROOT / r["filepath"]).convert("RGB")
    return (np.asarray(im.convert("L").resize((48, 48), Image.BILINEAR), np.float32),
            np.asarray(im.resize((224, 224), Image.BILINEAR), np.uint8))

with ThreadPoolExecutor(4) as ex:
    data = list(ex.map(load, rows))
X = np.stack([d[0] for d in data])
np.save(OUT / "cache/images224.npy", np.stack([d[1] for d in data]))

def unit(a):
    a = a.reshape(len(a), -1)
    a = a - a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

base = unit(X)
S = np.full((len(X), len(X)), -1, np.float32)
for k in range(4):
    for flip in (False, True):
        v = np.rot90(X, k, (1, 2))
        S = np.maximum(S, unit(v[:, :, ::-1] if flip else v) @ base.T)
S = np.maximum(S, S.T)
np.fill_diagonal(S, -1)

def cluster(th):
    parent = list(range(len(X)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j in zip(*np.where(np.triu(S > th, 1))):
        parent[find(i)] = find(j)
    ids = {}
    return np.array([ids.setdefault(find(i), len(ids)) for i in range(len(X))])

group = cluster(THRESH)
original = cluster(0.9995)   # strict: exact rotated/flipped copies only
labels = np.array([int(r["label"]) for r in rows])
members = collections.defaultdict(list)
for i, g in enumerate(group):
    members[g].append(i)

rng = np.random.default_rng(42)
split = np.empty(len(rows), dtype=object)
for c in range(5):
    gs = [g for g, m in members.items() if collections.Counter(labels[m]).most_common(1)[0][0] == c]
    rng.shuffle(gs)
    gs.sort(key=lambda g: -len(members[g]))     # large groups first, order random within a size
    count = {s: 0 for s in TARGET}
    for g in gs:
        s = max(TARGET, key=lambda s: TARGET[s] - count[s] / 600)
        count[s] += len(members[g])
        split[members[g]] = s

with open(OUT / "grouped_split.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["filepath", "class_name", "label", "original_id", "group_id", "split"])
    for i, r in enumerate(rows):
        w.writerow([r["filepath"], r["class_name"], r["label"], original[i], group[i], split[i]])

print("exact-copy originals:", len(set(original)), "| similarity groups:", len(set(group)))
for c in range(5):
    m = labels == c
    print(rows[np.where(m)[0][0]]["class_name"], {s: (int((m & (split == s)).sum()), len(set(original[m & (split == s)])), len(set(group[m & (split == s)]))) for s in TARGET}, "(files, originals, groups)")
tr, te = split == "train", split != "train"
old = np.array([r["split"] for r in rows])
print("max similarity test/val -> train, new split:", round(float(S[np.ix_(te, tr)].max()), 4))
print("old split: test files with a copy in train:", int((S[np.ix_(old == "test", old == "train")].max(1) > 0.9995).sum()))
