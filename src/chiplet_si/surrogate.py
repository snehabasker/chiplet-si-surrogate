"""Neural surrogate: design parameters -> |S11|, |S21|, |S31|, |S41| in dB over frequency.

Inputs are log-scaled geometry/loss, permittivity, a technology one-hot and the ratios
w/h, s/h, t/h that set the field pattern. Targets are 20 log10 |S| clipped at FLOOR_DB:
below that, crosstalk nulls are numerically deep but irrelevant to any design budget, and
leaving them in would let a few nulls dominate the loss.

Two models share one interface: a distance-weighted k-NN baseline and an MLP (PyTorch).
Hyper-parameters are chosen on the validation split; the test split is only reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import PARAM_NAMES

FLOOR_DB = -80.0
CURVE_LABELS = ("s11", "s21_next", "s31_thru", "s41_fext")
_IDX = {name: k for k, name in enumerate(PARAM_NAMES)}


def features(params: np.ndarray, tech: np.ndarray, n_tech: int = 2) -> np.ndarray:
    p = np.atleast_2d(params)
    w, s, t, h = (p[:, _IDX[k]] for k in ("w", "s", "t", "h"))
    cols = [
        np.log(w), np.log(s), np.log(t), np.log(h), p[:, _IDX["er"]],
        np.log(p[:, _IDX["tand"]]), np.log(p[:, _IDX["length"]]),
        np.log(w / h), np.log(s / h), np.log(t / h),
    ]
    onehot = np.eye(n_tech)[np.atleast_1d(tech).astype(int)]
    return np.column_stack([*cols, onehot])


def targets(curves: np.ndarray) -> np.ndarray:
    """(n, 4, F) complex -> (n, 4*F) dB, clipped at FLOOR_DB."""
    db = 20 * np.log10(np.maximum(np.abs(curves), 1e-12))
    return np.maximum(db, FLOOR_DB).reshape(len(curves), -1)


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        return cls(x.mean(0), np.maximum(x.std(0), 1e-8))

    def fwd(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inv(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean


class KNNSurrogate:
    def __init__(self, k: int = 5) -> None:
        self.k = k

    def fit(self, X: np.ndarray, Y: np.ndarray) -> KNNSurrogate:
        self.xs = Scaler.fit(X)
        self.X, self.Y = self.xs.fwd(X), Y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self.xs.fwd(X)
        d2 = ((Z[:, None, :] - self.X[None]) ** 2).sum(-1)
        nn = np.argsort(d2, axis=1)[:, : self.k]
        w = 1.0 / (np.sqrt(np.take_along_axis(d2, nn, 1)) + 1e-9)
        return (self.Y[nn] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


class MLPSurrogate:
    def __init__(self, hidden: int = 256, depth: int = 4, epochs: int = 1500, lr: float = 2e-3,
                 weight_decay: float = 1e-5, seed: int = 0, device: str | None = None) -> None:
        self.hidden, self.depth, self.epochs = hidden, depth, epochs
        self.lr, self.weight_decay, self.seed = lr, weight_decay, seed
        self.device = device
        self.history: list[tuple[int, float]] = []

    def _net(self, n_in: int, n_out: int):
        import torch.nn as nn

        layers, d = [], n_in
        for _ in range(self.depth):
            layers += [nn.Linear(d, self.hidden), nn.SiLU()]
            d = self.hidden
        layers.append(nn.Linear(d, n_out))
        return nn.Sequential(*layers)

    def fit(self, X: np.ndarray, Y: np.ndarray, X_val: np.ndarray | None = None,
            Y_val: np.ndarray | None = None) -> MLPSurrogate:
        import torch

        torch.manual_seed(self.seed)
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.xs, self.ys = Scaler.fit(X), Scaler.fit(Y)
        xt = torch.tensor(self.xs.fwd(X), dtype=torch.float32, device=dev)
        yt = torch.tensor(self.ys.fwd(Y), dtype=torch.float32, device=dev)
        self.net = self._net(X.shape[1], Y.shape[1]).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs)
        best, best_state = np.inf, None
        bs = min(256, len(X))
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(xt), device=dev)
            for i in range(0, len(xt), bs):
                b = perm[i : i + bs]
                loss = torch.nn.functional.smooth_l1_loss(self.net(xt[b]), yt[b], beta=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if X_val is not None and (ep % 25 == 0 or ep == self.epochs - 1):
                mae = float(np.abs(self.predict(X_val) - Y_val).mean())
                self.history.append((ep, mae))
                if mae < best:
                    best = mae
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.net.eval()
        dev = next(self.net.parameters()).device
        with torch.no_grad():
            z = self.net(torch.tensor(self.xs.fwd(X), dtype=torch.float32, device=dev))
        return self.ys.inv(z.cpu().numpy().astype(np.float64))

    def save(self, path: Path) -> None:
        import torch

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": {"hidden": self.hidden, "depth": self.depth},
            "state": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "x": (self.xs.mean, self.xs.std), "y": (self.ys.mean, self.ys.std),
        }, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> MLPSurrogate:
        import torch

        ck = torch.load(path, map_location=device, weights_only=False)
        m = cls(**ck["config"])
        m.xs, m.ys = Scaler(*ck["x"]), Scaler(*ck["y"])
        m.net = m._net(len(m.xs.mean), len(m.ys.mean)).to(device)
        m.net.load_state_dict(ck["state"])
        return m


def error_report(Y_true: np.ndarray, Y_pred: np.ndarray, freqs: np.ndarray,
                 f_eval: float = 16e9) -> dict[str, dict[str, float]]:
    """MAE / p95 / max absolute error in dB per curve, over the band and at f_eval."""
    nf = len(freqs)
    i = int(np.argmin(np.abs(freqs - f_eval)))
    out = {}
    for k, name in enumerate(CURVE_LABELS):
        e = np.abs(Y_true[:, k * nf : (k + 1) * nf] - Y_pred[:, k * nf : (k + 1) * nf])
        out[name] = {
            "mae_db": float(e.mean()),
            "p95_db": float(np.percentile(e, 95)),
            "max_db": float(e.max()),
            f"mae_db_at_{f_eval / 1e9:g}GHz": float(e[:, i].mean()),
        }
    return out
