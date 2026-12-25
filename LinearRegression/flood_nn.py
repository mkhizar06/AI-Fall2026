"""CS 414 AI - Assignment 2, Part (b)
3-layer feed-forward NN (n0 -> n1 -> n2 -> 1, sigmoid everywhere) from scratch in NumPy.
Usage:  python flood_nn.py path/to/flood_dataset_classification.csv [target_column]
With no arguments it reads flood_dataset_classification.csv from this folder.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARGS   = [] if "ipykernel" in sys.modules else sys.argv[1:]   # notebooks pass their own arguments
CSV    = Path(ARGS[0] if ARGS else "flood_dataset_classification.csv")
TARGET = ARGS[1] if len(ARGS) > 1 else None   # None -> "occured"
# The six features used in the report. "Disaster Type" is left out because it leaks the label.
FEATURES = ["Rainfall", "Elevation", "Slope", "distance", "time", "Latitude"]
LOG_FEATURES = ["Rainfall", "distance"]        # strongly right-skewed -> log(1+x)
N1, N2, EPOCHS, SEED = 8, 4, 100, 42
rng = np.random.default_rng(SEED)

# ---------- 1. load, understand, select features, split ----------
if not CSV.is_file():   # also look next to this script
    CSV = Path(globals().get("__file__", "notebook")).resolve().parent / CSV.name
if not CSV.is_file():
    raise SystemExit(f"Dataset not found: {CSV.name}\nDownload it from "
                     "https://www.kaggle.com/datasets/vijayaragulvr/flood-prediction\n"
                     "and put it in the same folder as this script.")
df = pd.read_csv(CSV).dropna()
# match column names regardless of case, spaces or underscores
key = lambda c: c.lower().replace(" ", "").replace("_", "")
cols = {key(c): c for c in df.columns}
wanted = FEATURES + [TARGET or "occured"]
missing = [w for w in wanted if key(w) not in cols]
if missing:
    raise SystemExit(f"Missing columns {missing}. The file has: {list(df.columns)}")
*FEATURES, TARGET = [cols[key(w)] for w in wanted]
for c in df.columns:
    if key(c) in map(key, LOG_FEATURES): df[c] = np.log1p(df[c])
print("Shape:", df.shape); print(df.describe().T[["mean","std","min","max"]]); print("Class balance:\n", df[TARGET].value_counts(normalize=True))
print("Selected features:", FEATURES)
X = df[FEATURES].values.astype(float); y = df[TARGET].values.astype(float)
y = (y > np.median(y)).astype(float) if len(np.unique(y)) > 2 else (y == y.max()).astype(float)
idx = rng.permutation(len(y)); n = len(y)
tr, va, te = idx[:int(.7*n)], idx[int(.7*n):int(.85*n)], idx[int(.85*n):]
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8          # scale using TRAIN statistics only
X = (X - mu) / sd
Xtr, ytr, Xva, yva, Xte, yte = X[tr].T, y[tr][None], X[va].T, y[va][None], X[te].T, y[te][None]
print("train/val/test:", Xtr.shape[1], Xva.shape[1], Xte.shape[1])

# ---------- 2. network (equations from Part (a)) ----------
g = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def init(n0):
    return dict(W1=rng.normal(0, .5, (N1, n0)), b1=np.zeros((N1, 1)),
                W2=rng.normal(0, .5, (N2, N1)), b2=np.zeros((N2, 1)),
                W3=rng.normal(0, .5, (1, N2)),  b3=np.zeros((1, 1)))
def forward(P, X):
    A1 = g(P["W1"] @ X + P["b1"]); A2 = g(P["W2"] @ A1 + P["b2"]); A3 = g(P["W3"] @ A2 + P["b3"])
    return A1, A2, A3
def cost(P, X, Y, lam=0.0):
    A3 = np.clip(forward(P, X)[2], 1e-12, 1 - 1e-12)
    J = -np.mean(Y*np.log(A3) + (1-Y)*np.log(1-A3))
    return J + lam/(2*X.shape[1]) * sum((P[k]**2).sum() for k in ("W1","W2","W3"))
def acc(P, X, Y): return np.mean((forward(P, X)[2] >= .5) == Y)
def backward(P, X, Y, lam=0.0):
    m = X.shape[1]; A1, A2, A3 = forward(P, X)
    dZ3 = A3 - Y;                          dW3 = dZ3 @ A2.T / m + lam/Xtr.shape[1]*P["W3"]; db3 = dZ3.mean(1, keepdims=True)
    dZ2 = (P["W3"].T @ dZ3) * A2*(1-A2);   dW2 = dZ2 @ A1.T / m + lam/Xtr.shape[1]*P["W2"]; db2 = dZ2.mean(1, keepdims=True)
    dZ1 = (P["W2"].T @ dZ2) * A1*(1-A1);   dW1 = dZ1 @ X.T  / m + lam/Xtr.shape[1]*P["W1"]; db1 = dZ1.mean(1, keepdims=True)
    return dict(W1=dW1, b1=db1, W2=dW2, b2=db2, W3=dW3, b3=db3)

# ---------- 3. training: batch GD / SGD ----------
def train(mode="batch", alpha=0.5, lam=0.0, epochs=EPOCHS, early_stop=0, verbose=False):
    P = init(Xtr.shape[0]); H = dict(tr=[], va=[], tr_acc=[], va_acc=[]); best = (np.inf, None)
    for ep in range(1, epochs+1):
        if mode == "batch":
            G = backward(P, Xtr, ytr, lam)
            for k in P: P[k] -= alpha*G[k]
        else:                                           # stochastic: one example per update
            for i in rng.permutation(Xtr.shape[1]):
                G = backward(P, Xtr[:, i:i+1], ytr[:, i:i+1], lam)
                for k in P: P[k] -= alpha*G[k]
        H["tr"].append(cost(P, Xtr, ytr)); H["va"].append(cost(P, Xva, yva))
        H["tr_acc"].append(acc(P, Xtr, ytr)); H["va_acc"].append(acc(P, Xva, yva))
        if verbose: print(f"{mode:5s} epoch {ep:3d}  train_loss {H['tr'][-1]:.4f}  val_loss {H['va'][-1]:.4f}  train_acc {H['tr_acc'][-1]:.3f}  val_acc {H['va_acc'][-1]:.3f}")
        if H["va"][-1] < best[0]: best = (H["va"][-1], {k: v.copy() for k, v in P.items()}, ep)
        elif early_stop and ep - best[2] >= early_stop: break
    if early_stop: P = best[1]
    return P, H

def curves(runs, title, fname):
    plt.figure(figsize=(7,4.5))
    for lab, H in runs: 
        l, = plt.plot(H["tr"], label=lab+" train"); plt.plot(H["va"], "--", color=l.get_color(), label=lab+" val")
    plt.xlabel("Epoch"); plt.ylabel("Cross-entropy loss"); plt.title(title); plt.legend(fontsize=7); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()

# (a) batch vs SGD, results after every epoch
Pb, Hb = train("batch", alpha=0.5, verbose=True)
Ps, Hs = train("sgd",   alpha=0.05, epochs=30, verbose=True)
curves([("Batch GD", Hb)], "Epoch vs loss - Batch GD", "loss_batch.png")
curves([("SGD", Hs)],      "Epoch vs loss - Stochastic GD", "loss_sgd.png")

# (b) different learning rates
rows, runs = [], []
for mode, alphas, ep in (("batch", [0.01, 0.1, 0.5, 2.0], EPOCHS), ("sgd", [0.001, 0.01, 0.05, 0.2], 30)):
    for a in alphas:
        P, H = train(mode, a, epochs=ep); runs.append((f"{mode} a={a}", H))
        rows.append(dict(method=mode, alpha=a, epochs=ep, train_loss=H["tr"][-1], val_loss=H["va"][-1],
                         train_acc=acc(P, Xtr, ytr), val_acc=acc(P, Xva, yva), test_acc=acc(P, Xte, yte)))
curves([r for r in runs if r[0].startswith("batch")], "Learning-rate experiment - Batch GD", "lr_batch.png")
curves([r for r in runs if r[0].startswith("sgd")],   "Learning-rate experiment - SGD", "lr_sgd.png")
res = pd.DataFrame(rows).round(4); print(res.to_string()); res.to_csv("lr_results.csv", index=False)

# (c) over/under-fitting diagnosis + fixes
best = res.sort_values("val_acc", ascending=False).iloc[0]; print("\nBest LR setting:", best.to_dict())
gap = best.train_acc - best.val_acc
print(f"Train-val accuracy gap = {gap:.3f}.  High train acc & big gap -> overfitting; both low -> underfitting.")
mode, a = best.method, best.alpha; ep = int(best.epochs)
fixes = {"baseline": dict(), "L2 (lambda=1)": dict(lam=1.0), "L2 (lambda=5)": dict(lam=5.0), "early stopping": dict(early_stop=10)}
fr, fruns = [], []
for name, kw in fixes.items():
    P, H = train(mode, a, epochs=ep, **kw); fruns.append((name, H))
    fr.append(dict(setting=name, train_acc=acc(P, Xtr, ytr), val_acc=acc(P, Xva, yva), test_acc=acc(P, Xte, yte)))
curves(fruns, "Effect of regularisation / early stopping", "fix_overfit.png")
print(pd.DataFrame(fr).round(4).to_string())
pd.DataFrame(fr).round(4).to_csv("fix_results.csv", index=False)

# (d) removing under-fitting in batch GD: larger learning rate and more epochs
ur, uruns = [], []
for name, a, ep in (("alpha=0.5, 100 ep", 0.5, 100), ("alpha=2, 100 ep", 2.0, 100), ("alpha=2, 1000 ep", 2.0, 1000)):
    P, H = train("batch", a, epochs=ep); uruns.append((name, H))
    ur.append(dict(setting=name, train_loss=H["tr"][-1], val_loss=H["va"][-1],
                   train_acc=acc(P, Xtr, ytr), val_acc=acc(P, Xva, yva), test_acc=acc(P, Xte, yte)))
curves(uruns, "Fixing under-fitting in Batch GD", "fix_underfit.png")
print(pd.DataFrame(ur).round(4).to_string())
pd.DataFrame(ur).round(4).to_csv("underfit_results.csv", index=False)