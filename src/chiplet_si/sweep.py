"""Design-space sweep: quasi-random designs per technology -> simulated S-parameter dataset.

Geometric parameters and loss tangent are sampled log-uniformly (they span decades),
permittivity uniformly, with a scrambled Sobol sequence. For the symmetric coupled pair the
4-port is fully described by S11, S21 (NEXT), S31 (thru) and S41 (FEXT); those four complex
curves are stored per design. Splits are assigned here, once, so every model sees the same
held-out designs.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .channel import DEFAULT_FREQS, simulate
from .geometry import PARAM_NAMES, TECH_RANGES, CoupledMicrostrip

LOG_PARAMS = {"w", "s", "t", "h", "length", "tand"}
TECHS = tuple(TECH_RANGES)
CURVES = ("s11", "s21", "s31", "s41")


def sample_designs(tech: str, n: int, seed: int) -> list[CoupledMicrostrip]:
    if tech not in TECH_RANGES:
        raise ValueError(f"unknown technology {tech!r}; choose from {TECHS}")
    ranges = TECH_RANGES[tech]
    m = max(0, int(np.ceil(np.log2(max(n, 1)))))  # draw a power of two (Sobol balance), keep n
    u = qmc.Sobol(d=len(PARAM_NAMES), scramble=True, seed=seed).random_base2(m)[:n]
    designs = []
    for row in u:
        p = {}
        for k, name in enumerate(PARAM_NAMES):
            lo, hi = ranges[name]
            if name in LOG_PARAMS:
                p[name] = float(np.exp(np.log(lo) + row[k] * (np.log(hi) - np.log(lo))))
            else:
                p[name] = float(lo + row[k] * (hi - lo))
        designs.append(CoupledMicrostrip(**p))
    return designs


def _run(g: CoupledMicrostrip) -> tuple[np.ndarray, float, float]:
    r = simulate(g, DEFAULT_FREQS)
    curves = np.stack([r.S[:, 0, 0], r.S[:, 1, 0], r.S[:, 2, 0], r.S[:, 3, 0]])
    return curves.astype(np.complex64), r.z_even, r.z_odd


def run_sweep(
    n_per_tech: int,
    out: Path,
    *,
    seed: int = 0,
    techs: tuple[str, ...] = TECHS,
    workers: int | None = None,
    split: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, object]:
    t0 = time.perf_counter()
    designs, tech_idx = [], []
    for k, tech in enumerate(techs):
        designs += sample_designs(tech, n_per_tech, seed + k)
        tech_idx += [TECHS.index(tech)] * n_per_tech
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run, designs, chunksize=16))

    n = len(designs)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_tr, n_va = int(split[0] * n), int(split[1] * n)
    splits = np.empty(n, dtype="<U5")
    splits[order[:n_tr]] = "train"
    splits[order[n_tr : n_tr + n_va]] = "val"
    splits[order[n_tr + n_va :]] = "test"

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        params=np.array([[getattr(g, p) for p in PARAM_NAMES] for g in designs]),
        param_names=np.array(PARAM_NAMES),
        tech=np.array(tech_idx, dtype=np.int8),
        tech_names=np.array(TECHS),
        freqs=DEFAULT_FREQS,
        curves=np.stack([r[0] for r in results]),  # (n, 4, F): s11, s21, s31, s41
        curve_names=np.array(CURVES),
        z_even=np.array([r[1] for r in results]),
        z_odd=np.array([r[2] for r in results]),
        split=splits,
        seed=seed,
    )
    stats = {
        "designs": n,
        "per_tech": {t: n_per_tech for t in techs},
        "splits": {s: int((splits == s).sum()) for s in ("train", "val", "test")},
        "seconds": round(time.perf_counter() - t0, 1),
        "workers": workers,
        "out": str(out),
    }
    return stats


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
