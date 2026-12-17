"""Command line: chiplet-si <simulate|sweep> ..."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .channel import simulate
from .geometry import MM, UM, CoupledMicrostrip
from .sweep import TECHS, run_sweep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chiplet-si")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="simulate one design (lengths in um / mm)")
    s.add_argument("--w", type=float, required=True, help="trace width, um")
    s.add_argument("--s", type=float, required=True, help="spacing, um")
    s.add_argument("--t", type=float, required=True, help="thickness, um")
    s.add_argument("--h", type=float, required=True, help="dielectric height, um")
    s.add_argument("--er", type=float, required=True)
    s.add_argument("--tand", type=float, required=True)
    s.add_argument("--length", type=float, required=True, help="mm")
    s.add_argument("--at", type=float, nargs="+", default=[16.0], help="report freqs, GHz")

    w = sub.add_parser("sweep", help="simulate a quasi-random design sweep")
    w.add_argument("--n", type=int, default=2000, help="designs per technology")
    w.add_argument("--tech", choices=[*TECHS, "both"], default="both")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--workers", type=int, default=None)
    w.add_argument("--out", type=Path, default=Path("data/sweep.npz"))

    t = sub.add_parser("train", help="train k-NN + MLP surrogates, report val/test error")
    t.add_argument("--data", type=Path, default=Path("data/sweep.npz"))
    t.add_argument("--model", type=Path, default=Path("data/surrogate.pt"))
    t.add_argument("--report", type=Path, default=Path("reports/surrogate.json"))
    t.add_argument("--epochs", type=int, default=1500)

    b = sub.add_parser("benchmark-opt", help="surrogate-guided vs solver-grid inverse design")
    b.add_argument("--model", type=Path, default=Path("data/surrogate.pt"))
    b.add_argument("--n", type=int, default=30, help="scenarios")
    b.add_argument("--seed", type=int, default=1234)
    b.add_argument("--workers", type=int, default=None)
    b.add_argument("--report", type=Path, default=Path("reports/inverse_design.json"))

    a = ap.parse_args(argv)
    if a.cmd == "simulate":
        g = CoupledMicrostrip(w=a.w * UM, s=a.s * UM, t=a.t * UM, h=a.h * UM, er=a.er,
                              tand=a.tand, length=a.length * MM)
        r = simulate(g)
        out = {"z_even": round(r.z_even, 2), "z_odd": round(r.z_odd, 2)}
        for f in a.at:
            out[f"{f:g}GHz"] = {k: round(v, 3) for k, v in r.at(f * 1e9).items()}
        print(json.dumps(out, indent=2))
    elif a.cmd == "sweep":
        techs = TECHS if a.tech == "both" else (a.tech,)
        stats = run_sweep(a.n, a.out, seed=a.seed, techs=techs, workers=a.workers)
        print(json.dumps(stats, indent=2))
    elif a.cmd == "train":
        from .train import train_and_report

        report = train_and_report(a.data, a.model, a.report, epochs=a.epochs)
        print(json.dumps(report["summary"], indent=2))
    elif a.cmd == "benchmark-opt":
        from .optimize import benchmark
        from .surrogate import MLPSurrogate

        result = benchmark(MLPSurrogate.load(a.model), n=a.n, seed=a.seed, workers=a.workers)
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(result, indent=2))
        print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
