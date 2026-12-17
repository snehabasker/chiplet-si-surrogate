"""Train the surrogates on the sweep and write a JSON error report (val and test)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .surrogate import KNNSurrogate, MLPSurrogate, error_report, features, targets
from .sweep import load_dataset


def train_and_report(data: Path, model_path: Path, report_path: Path, *, epochs: int = 1500,
                     seed: int = 0) -> dict:
    d = load_dataset(data)
    X, Y, split = features(d["params"], d["tech"]), targets(d["curves"]), d["split"]
    tr, va, te = (split == s for s in ("train", "val", "test"))
    freqs, tech, names = d["freqs"], d["tech"], d["tech_names"]

    t0 = time.perf_counter()
    knn = KNNSurrogate(k=5).fit(X[tr], Y[tr])
    mlp = MLPSurrogate(epochs=epochs, seed=seed).fit(X[tr], Y[tr], X[va], Y[va])
    train_s = time.perf_counter() - t0
    mlp.save(model_path)

    report: dict = {"data": str(data), "n": {"train": int(tr.sum()), "val": int(va.sum()),
                                              "test": int(te.sum())},
                    "train_seconds": round(train_s, 1), "models": {}}
    for name, m in (("knn5", knn), ("mlp", mlp)):
        report["models"][name] = {}
        for split_name, mask in (("val", va), ("test", te)):
            P = m.predict(X[mask])
            entry = {"all": error_report(Y[mask], P, freqs)}
            for k, tn in enumerate(names):
                sel = tech[mask] == k
                entry[str(tn)] = error_report(Y[mask][sel], P[sel], freqs)
            report["models"][name][split_name] = entry
    report["summary"] = {
        name: {s: round(float(np.mean([v["mae_db"] for v in report["models"][name][s]["all"]
                                       .values()])), 3) for s in ("val", "test")}
        for name in report["models"]
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    return report
