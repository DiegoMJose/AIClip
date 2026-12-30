"""Learned clip ranker and its training loop.

Training compares pairs of clips and teaches the network which one did better, so
it learns order rather than exact view counts.
"""

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from fingerprint import MODEL_INPUT_DIM, build_model_input
from networks import ViralPredictorNet


class FeatureNormalizer:
    """Z-score scaler for the 36-dim model input. The dims have wildly different
    ranges (word_count vs face_x in [0,1]); without scaling the net can't learn.
    Fit on TRAIN only, reused at inference. Identity until fitted."""

    def __init__(self):
        self.mean = None
        self.std = None
        self.fitted = False

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean) / self.std if self.fitted else X

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str):
        np.savez(path, mean=self.mean, std=self.std, fitted=self.fitted)

    def load(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.mean, self.std, self.fitted = d["mean"], d["std"], bool(d["fitted"])
        return self


class ClipRanker:
    """Learned clip ranker. Consumes the 32-dim
    fingerprint + source/baseline context, normalized, and outputs a
    clip-worthiness score. Untrained = random weights (plumbing only)."""

    INPUT_DIM = MODEL_INPUT_DIM

    def __init__(self, device: Optional[str] = None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.net = ViralPredictorNet(input_size=MODEL_INPUT_DIM).to(device)
        self.normalizer = FeatureNormalizer()
        self.is_trained = False

    def _matrix(self, suggestions: List[dict], context: dict = None) -> np.ndarray:
        return np.array([build_model_input(s, context) for s in suggestions], dtype=np.float32)

    def score_batch(self, suggestions: List[dict], context: dict = None) -> List[float]:
        if not suggestions:
            return []
        X = self.normalizer.transform(self._matrix(suggestions, context))
        self.net.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32, device=self.device)
            out = self.net(t).cpu().numpy().ravel()
        return [float(v) for v in out]

    def score(self, suggestion: dict, context: dict = None) -> float:
        return self.score_batch([suggestion], context)[0]

    def save(self, path: str):
        torch.save(self.net.state_dict(), path + ".pth")
        self.normalizer.save(path + ".norm.npz")

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path + ".pth", map_location=self.device))
        self.normalizer.load(path + ".norm.npz")
        self.is_trained = True
        return self


def _spearman(a, b) -> float:
    """Rank correlation: did predicted ORDER match true ORDER? (1.0 = perfect)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2:
        return 0.0
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def precision_at_k(pred, true, k: int = 10) -> float:
    """Of the model's top-k picks, what fraction are in the TRUE top-k?"""
    pred, true = np.asarray(pred), np.asarray(true)
    k = min(k, len(pred))
    top_pred = set(pred.argsort()[::-1][:k])
    top_true = set(true.argsort()[::-1][:k])
    return len(top_pred & top_true) / k


def train_ranker(ranker: "ClipRanker", X, y, steps: int = 1500, pairs_per_step: int = 512,
                 lr: float = 2e-3, val_frac: float = 0.2, seed: int = 0, verbose: bool = True):
    """Train the ClipRanker with PAIRWISE ranking loss: each STEP samples random
    pairs (i,j) and pushes score(i) > score(j) when y_i > y_j. Learns ORDER, not
    absolute scores. One step = one gradient update (~80 proved far too few;
    ~1500 converges on the synthetic rule). Normalizer fit on TRAIN only.
    Returns (history, val_rankcorr, val_p@k, val_preds, val_true)."""
    rng = np.random.default_rng(seed)
    n = len(X); idx = rng.permutation(n); cut = int(n * (1 - val_frac)) if val_frac > 0 else n
    tr, va = idx[:cut], (idx[cut:] if val_frac > 0 else idx[:cut])
    Xtr = ranker.normalizer.fit_transform(X[tr]); ytr = y[tr]
    Xva = ranker.normalizer.transform(X[va]);     yva = y[va]
    dev = ranker.device
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(ranker.net.parameters(), lr=lr)
    loss_fn = nn.MarginRankingLoss(margin=0.1)
    history = []
    log_every = max(1, steps // 60)
    for ep in range(steps):
        ranker.net.train()
        i = rng.integers(0, len(tr), size=pairs_per_step)
        j = rng.integers(0, len(tr), size=pairs_per_step)
        si = ranker.net(Xtr_t[i]).squeeze(1)
        sj = ranker.net(Xtr_t[j]).squeeze(1)
        target = torch.where(ytr_t[i] >= ytr_t[j], 1.0, -1.0)
        loss = loss_fn(si, sj, target)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % log_every == 0 or ep == steps - 1:
            ranker.net.eval()
            with torch.no_grad():
                pv = ranker.net(Xva_t).squeeze(1).cpu().numpy()
            rc, pk = _spearman(pv, yva), precision_at_k(pv, yva, 10)
            history.append((ep, float(loss.item()), rc, pk))
            if verbose:
                print(f"  step {ep:4d}  pair_loss={loss.item():.4f}  val_rankcorr={rc:.3f}  val_p@10={pk:.2f}")
    ranker.is_trained = True
    ranker.net.eval()
    with torch.no_grad():
        pv = ranker.net(Xva_t).squeeze(1).cpu().numpy()
    return history, _spearman(pv, yva), precision_at_k(pv, yva, 10), pv, yva
