"""Shared modeling pipeline for the earnings-call volatility project.

Same code as notebooks/03_attention_extension.ipynb (Check-in 3), refactored into
functions so later notebooks can import it instead of copying cells. The only change
is that data (sequences, target, split) is passed in as arguments instead of being
read from notebook globals, and the input size is taken from the embeddings, so the
same code works for MiniLM (384-d) and FinBERT (768-d).

Usage from a notebook in notebooks/:
    import sys; sys.path.append("../src")
    from pipeline import *
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

DATA_DIR = "../data"

# Locked configs from Check-in 3 (selected on validation with 3-seed robust selection)
LOCK = {"mean": dict(d=32, hidden=4, dropout=0.7, lr=1e-3),
        "attn": dict(d=16, hidden=4, dropout=0.7, lr=1e-3)}


# ---------------------------------------------------------------- data
def load_data(path=f"{DATA_DIR}/processed/dec_clean.csv"):
    """Calls with a defined surprise (1,710), the paper's surprise target, and the date split."""
    data = (pd.read_csv(path, parse_dates=["day_earnings"])
              .dropna(subset=["surprise3_q"]).reset_index(drop=True))
    y = data["surprise3_q"].to_numpy(np.float32)
    split = data["split"].to_numpy(str)
    return data, y, split


def raw_vol_target(data, split):
    """Raw 3-day log volatility, centered on the training mean (the positive control)."""
    y3 = data["y3"].to_numpy(np.float32)
    return y3 - y3[split == "train"].mean()


def build_seqs(E, chunks, data, split):
    """One standardized (n_chunks, d) tensor per call, in the same order as `data`.
    Standardized with mean/sd from TRAIN chunks only."""
    rows_by_call = chunks.groupby("id").indices
    tr_rows = np.concatenate([rows_by_call[i] for i in data.loc[split == "train", "id"]])
    mu, sd = E[tr_rows].mean(0), E[tr_rows].std(0) + 1e-8
    seqs = [torch.from_numpy((E[rows_by_call[i]] - mu) / sd).float() for i in data["id"]]
    return seqs, rows_by_call


# ---------------------------------------------------------------- batching
class CallSeqDataset(Dataset):
    def __init__(self, seqs, y): self.seqs, self.y = seqs, y
    def __len__(self): return len(self.seqs)
    def __getitem__(self, i): return self.seqs[i], self.y[i]


def collate(batch):
    """Pad to the longest call in the batch; mask marks real chunks (True) vs padding."""
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    X = pad_sequence(xs, batch_first=True)
    mask = torch.arange(X.shape[1])[None, :] < lengths[:, None]
    return X, mask, torch.tensor(np.array(ys)).unsqueeze(1)


def make_seq_loaders(seqs, target, split, batch_size=32):
    out = {}
    for s in ["train", "val", "test"]:
        idx = np.where(split == s)[0]
        out[s] = DataLoader(CallSeqDataset([seqs[i] for i in idx], target[idx]),
                            batch_size=batch_size, shuffle=(s == "train"), collate_fn=collate)
    return out


# ---------------------------------------------------------------- model
class PoolHead(nn.Module):
    """Chunk sequence -> pooled call vector -> small MLP head.
    pooling="mean": masked mean.  pooling="attn": one learned query, scaled dot-product, masked softmax."""
    def __init__(self, d_in=384, d=32, hidden=8, dropout=0.5, pooling="mean"):
        super().__init__()
        self.pooling, self.d = pooling, d
        self.W_v = nn.Linear(d_in, d)
        if pooling == "attn":
            self.W_k = nn.Linear(d_in, d, bias=False)
            self.q = nn.Parameter(torch.randn(d) / d ** 0.5)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, X, mask):
        V = self.W_v(X)
        if self.pooling == "mean":
            w = mask.float() / mask.sum(1, keepdim=True)
        else:
            scores = (self.W_k(X) @ self.q) / self.d ** 0.5
            scores = scores.masked_fill(~mask, float("-inf"))
            w = scores.softmax(dim=1)
        self.last_weights = w.detach()
        return self.head((w.unsqueeze(-1) * V).sum(1))


# ---------------------------------------------------------------- training
def mse(p, t):
    return float(np.mean((p - t) ** 2))


@torch.no_grad()
def predict_seq(model, loader):
    model.eval()
    P, Y = [], []
    for X, m, yb in loader:
        P.append(model(X, m)); Y.append(yb)
    return torch.cat(P).squeeze(1).numpy(), torch.cat(Y).squeeze(1).numpy()


def train_pool(pooling, seqs, target, split, seed=0, d=32, hidden=8, dropout=0.5,
               lr=1e-3, wd=1e-2, batch_size=32, max_epochs=300, patience=20, _retry=True):
    """Adam + MSE, early stopping on validation MSE, best weights restored.
    If the best epoch lands within 10% of the cap, retrain once with twice the cap."""
    torch.manual_seed(seed); np.random.seed(seed)
    loaders = make_seq_loaders(seqs, target, split, batch_size)
    model = PoolHead(d_in=seqs[0].shape[1], pooling=pooling, d=d, hidden=hidden, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, wait, hist = float("inf"), None, 0, {"train": [], "val": []}
    for epoch in range(max_epochs):
        model.train(); tot = 0.0
        for X, m, yb in loaders["train"]:
            opt.zero_grad(); loss = nn.functional.mse_loss(model(X, m), yb)
            loss.backward(); opt.step(); tot += loss.item() * len(yb)
        hist["train"].append(tot / len(loaders["train"].dataset))
        pv, tv = predict_seq(model, loaders["val"]); hist["val"].append(mse(pv, tv))
        if hist["val"][-1] < best:
            best, wait = hist["val"][-1], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    best_epoch = int(np.argmin(hist["val"]))
    if _retry and best_epoch >= 0.9 * max_epochs:
        print(f"  [{pooling}] best epoch {best_epoch} near cap {max_epochs}: retrying with {2 * max_epochs}")
        return train_pool(pooling, seqs, target, split, seed, d, hidden, dropout, lr, wd,
                          batch_size, 2 * max_epochs, patience, _retry=False)
    model.load_state_dict(best_state)
    return model, hist, loaders, best_epoch


def ensemble_test(pooling, cfg, seqs, target, split, n_seeds=5):
    """Train n_seeds models with a locked config; return the averaged test predictions,
    the per-seed test MSEs, and the per-seed best epochs."""
    preds, mses, bes = [], [], []
    for seed in range(n_seeds):
        model, hist, loaders, be = train_pool(pooling, seqs, target, split, seed=seed, **cfg)
        p, t = predict_seq(model, loaders["test"])
        preds.append(p); mses.append(mse(p, t)); bes.append(be)
    return np.mean(preds, 0), mses, bes


# ---------------------------------------------------------------- evaluation
def cluster_boot(y, preds, groups, B=2000, seed=0):
    """Company-clustered bootstrap of (predict-zero MSE - model MSE) for each model.
    The same company draws are used for every model, so model differences are paired."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    gains = {k: np.empty(B) for k in preds}
    for b in range(B):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in draw])
        base = np.mean(y[idx] ** 2)
        for k, p in preds.items():
            gains[k][b] = base - np.mean((p[idx] - y[idx]) ** 2)
    return gains


def summarize(gains, y, preds):
    rows = []
    for k, g in gains.items():
        lo, hi = np.percentile(g, [2.5, 97.5])
        rows.append({"model": k, "test_mse": np.mean((preds[k] - y) ** 2),
                     "gain_vs_zero": np.mean(y ** 2) - np.mean((preds[k] - y) ** 2),
                     "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).round(4)


def paired_diff(gains, a, b):
    """Mean and 95% CI of gain[a] - gain[b] over the same bootstrap draws."""
    d = gains[a] - gains[b]
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)