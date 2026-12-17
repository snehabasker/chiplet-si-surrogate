"""Inverse design: densest routing (min pitch w + s) that meets an SI budget.

A scenario fixes what the process and floorplan fix (technology, stackup h / t / er / tand,
channel length, data rate) and gives budgets on the band up to Nyquist (f_N = rate / 2):

    max IL(f <= f_N) <= il_max_db,  max FEXT(f <= f_N) <= fext_max_db,
    max NEXT(f <= f_N) <= next_max_db

Two searches over (w, s) are compared:

* surrogate-guided: score a fine log grid with the surrogate, walk the predicted-feasible
  designs in order of pitch and re-simulate each with the field solver until one passes
  (at most ``max_verify`` solver calls). Only a solver-verified design is ever returned.
* solver grid: brute-force a coarser grid with the field solver (the reference).

Budget values here are examples ("UCIe-inspired"), not numbers from any specification.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from .channel import DEFAULT_FREQS, simulate
from .geometry import PARAM_NAMES, TECH_RANGES, CoupledMicrostrip
from .sweep import TECHS


@dataclass(frozen=True)
class Scenario:
    tech: str
    t: float
    h: float
    er: float
    tand: float
    length: float
    rate_gtps: float
    il_max_db: float
    fext_max_db: float
    next_max_db: float

    @property
    def f_nyq(self) -> float:
        return self.rate_gtps * 1e9 / 2

    def design(self, w: float, s: float) -> CoupledMicrostrip:
        return CoupledMicrostrip(w=w, s=s, t=self.t, h=self.h, er=self.er, tand=self.tand,
                                 length=self.length)


@dataclass
class Outcome:
    method: str
    w: float | None
    s: float | None
    pitch: float | None
    solver_calls: int
    seconds: float
    metrics: dict[str, float] | None

    @property
    def found(self) -> bool:
        return self.pitch is not None


def band_metrics(il_db, fext_db, next_db, freqs, f_nyq) -> np.ndarray:
    """Worst case over the band f <= f_N; arrays may be (F,) or (n, F). Returns (..., 3)."""
    m = np.asarray(freqs) <= f_nyq + 1e-6
    return np.stack([il_db[..., m].max(-1), fext_db[..., m].max(-1), next_db[..., m].max(-1)],
                    axis=-1)


def _limits(sc: Scenario) -> np.ndarray:
    return np.array([sc.il_max_db, sc.fext_max_db, sc.next_max_db])


def solver_metrics(sc: Scenario, w: float, s: float) -> np.ndarray:
    r = simulate(sc.design(w, s), DEFAULT_FREQS)
    return band_metrics(r.il_db, r.fext_db, r.next_db, r.freqs, sc.f_nyq)


def _solver_metrics_args(args) -> np.ndarray:
    return solver_metrics(*args)


def ws_grid(tech: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    (wl, wh), (sl, sh) = TECH_RANGES[tech]["w"], TECH_RANGES[tech]["s"]
    W, S = np.meshgrid(np.geomspace(wl, wh, n), np.geomspace(sl, sh, n), indexing="ij")
    return W.ravel(), S.ravel()


def surrogate_search(sc: Scenario, model, *, n_grid: int = 150, max_verify: int = 8,
                     margin_db: float = 0.0) -> Outcome:
    from .surrogate import features

    t0 = time.perf_counter()
    W, S = ws_grid(sc.tech, n_grid)
    p = np.zeros((len(W), len(PARAM_NAMES)))
    for k, name in enumerate(PARAM_NAMES):
        p[:, k] = {"w": W, "s": S}.get(name, getattr(sc, name, None))
    X = features(p, np.full(len(W), TECHS.index(sc.tech)))
    nf = len(DEFAULT_FREQS)
    Y = model.predict(X).reshape(len(W), 4, nf)
    pred = band_metrics(-Y[:, 2], Y[:, 3], Y[:, 1], DEFAULT_FREQS, sc.f_nyq)
    ok = np.all(pred <= _limits(sc) - margin_db, axis=1)
    order = [i for i in np.argsort(W + S) if ok[i]]
    calls = 0
    for i in order[:max_verify]:
        calls += 1
        m = solver_metrics(sc, W[i], S[i])
        if np.all(m <= _limits(sc)):
            return Outcome("surrogate", W[i], S[i], W[i] + S[i], calls,
                           time.perf_counter() - t0, dict(zip(("il", "fext", "next"), m.tolist(),
                                                               strict=True)))
    return Outcome("surrogate", None, None, None, calls, time.perf_counter() - t0, None)


def solver_grid_search(sc: Scenario, *, n_grid: int = 30, pool: ProcessPoolExecutor | None = None
                       ) -> Outcome:
    t0 = time.perf_counter()
    W, S = ws_grid(sc.tech, n_grid)
    args = [(sc, w, s) for w, s in zip(W, S, strict=True)]
    if pool is None:
        M = np.array([_solver_metrics_args(a) for a in args])
    else:
        M = np.array(list(pool.map(_solver_metrics_args, args, chunksize=8)))
    ok = np.all(M <= _limits(sc), axis=1)
    if not ok.any():
        return Outcome("solver_grid", None, None, None, len(W), time.perf_counter() - t0, None)
    i = int(np.argmin(np.where(ok, W + S, np.inf)))
    return Outcome("solver_grid", W[i], S[i], W[i] + S[i], len(W), time.perf_counter() - t0,
                   dict(zip(("il", "fext", "next"), M[i].tolist(), strict=True)))


# Example budgets per technology (dB, worst case up to Nyquist). Not spec values.
EXAMPLE_BUDGETS = {
    "interposer": {"il_max_db": (2.0, 4.0), "fext_max_db": (-30.0, -22.0),
                   "next_max_db": (-22.0, -15.0)},
    "organic": {"il_max_db": (2.0, 5.0), "fext_max_db": (-22.0, -14.0),
                "next_max_db": (-20.0, -13.0)},
}


def random_scenarios(n: int, seed: int) -> list[Scenario]:
    """Scenarios with stackups drawn inside the training ranges (seed disjoint from sweep)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        tech = TECHS[k % len(TECHS)]
        r, b = TECH_RANGES[tech], EXAMPLE_BUDGETS[tech]

        def logu(lo_hi):
            return float(np.exp(rng.uniform(np.log(lo_hi[0]), np.log(lo_hi[1]))))

        lo_len, hi_len = r["length"]
        out.append(Scenario(
            tech=tech, t=logu(r["t"]), h=logu(r["h"]), er=float(rng.uniform(*r["er"])),
            tand=logu(r["tand"]), length=logu((lo_len, hi_len * 0.6)),
            rate_gtps=float(rng.choice([8.0, 16.0, 24.0, 32.0])),
            il_max_db=float(rng.uniform(*b["il_max_db"])),
            fext_max_db=float(rng.uniform(*b["fext_max_db"])),
            next_max_db=float(rng.uniform(*b["next_max_db"])),
        ))
    return out


def benchmark(model, n: int = 30, seed: int = 1234, *, workers: int | None = None,
              n_solver_grid: int = 30, n_sur_grid: int = 150, max_verify: int = 8) -> dict:
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc in random_scenarios(n, seed):
            ref = solver_grid_search(sc, n_grid=n_solver_grid, pool=pool)
            sur = surrogate_search(sc, model, n_grid=n_sur_grid, max_verify=max_verify)
            rows.append({"scenario": asdict(sc), "solver_grid": asdict(ref),
                         "surrogate": asdict(sur)})
    both = [r for r in rows if r["solver_grid"]["pitch"] and r["surrogate"]["pitch"]]
    ref_found = [r for r in rows if r["solver_grid"]["pitch"]]
    ratios = [r["surrogate"]["pitch"] / r["solver_grid"]["pitch"] for r in both]
    summary = {
        "scenarios": n,
        "feasible_by_solver_grid": len(ref_found),
        "surrogate_found_verified": sum(1 for r in rows if r["surrogate"]["pitch"]),
        "surrogate_found_where_grid_found": len(both),
        "surrogate_found_where_grid_did_not": sum(
            1 for r in rows if r["surrogate"]["pitch"] and not r["solver_grid"]["pitch"]),
        "pitch_ratio_surrogate_over_grid": {
            "median": float(np.median(ratios)) if ratios else None,
            "max": float(np.max(ratios)) if ratios else None,
            "min": float(np.min(ratios)) if ratios else None,
        },
        "solver_calls_per_scenario": {
            "surrogate_mean": float(np.mean([r["surrogate"]["solver_calls"] for r in rows])),
            "solver_grid": n_solver_grid**2,
        },
        "seconds_per_scenario": {
            "surrogate_mean": float(np.mean([r["surrogate"]["seconds"] for r in rows])),
            "solver_grid_mean": float(np.mean([r["solver_grid"]["seconds"] for r in rows])),
        },
    }
    return {"summary": summary, "rows": rows}
