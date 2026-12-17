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

    g = sub.add_parser("agent", help="ask the simulation assistant a question")
    g.add_argument("question")
    g.add_argument("--provider", choices=["anthropic", "ollama"], default="anthropic")
    g.add_argument("--model", default=None, help="default: claude-opus-5-5 / qwen2.5:7b")
    g.add_argument("--show-tools", action="store_true")

    e = sub.add_parser("evaluate-agent", help="run the agent eval set")
    e.add_argument("--provider", choices=["anthropic", "ollama"], default="ollama")
    e.add_argument("--model", default=None)
    e.add_argument("--check-only", action="store_true",
                   help="offline: replay scripted reference runs through tools and scorer")
    e.add_argument("--cases", type=Path, default=Path("eval/agent/cases.jsonl"))
    e.add_argument("--only", nargs="*", default=None, help="case ids to run")
    e.add_argument("--report", type=Path, default=None)
    e.add_argument("--rescore", type=Path, default=None, metavar="REPORT",
                   help="re-score a saved report's transcripts with the current scorer "
                        "(no model calls); written to --report, default: in place")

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
    elif a.cmd == "agent":
        from .agent.loop import make_backend, run_agent

        run = run_agent(a.question, make_backend(a.provider, a.model))
        if a.show_tools:
            for c in run.tool_calls:
                print(f"[tool] {c.name}({json.dumps(c.input)}) -> "
                      f"{c.error or json.dumps(c.result)[:300]}")
        print(run.final_text or f"(no answer: stop={run.stop} {run.error or ''})")
        return 0 if run.stop == "end_turn" else 1
    elif a.cmd == "evaluate-agent":
        return _evaluate_agent(a)
    return 0


def _evaluate_agent(a) -> int:
    from .agent.evaluate import load_cases, score_case, summarize
    from .agent.loop import make_backend, run_agent
    from .agent.tools import Session

    cases = load_cases(a.cases)
    if a.rescore:
        from .agent.evaluate import rescore

        out = rescore(json.loads(a.rescore.read_text()), cases)
        (a.report or a.rescore).write_text(json.dumps(out, indent=2))
        print(json.dumps(out["summary"], indent=2))
        return 0
    if a.only:
        cases = [c for c in cases if c["id"] in set(a.only)]
    if a.check_only:
        from .agent.fake import scripted_backend

        backend_for = scripted_backend
        provider, model = "scripted", "reference"
    else:
        backend = make_backend(a.provider, a.model)
        backend_for = lambda _cid: backend  # noqa: E731
        provider, model = backend.provider, backend.model
    scored, transcripts = [], []
    for case in cases:
        run = run_agent(case["question"], backend_for(case["id"]), Session())
        s = score_case(case, run)
        scored.append(s)
        transcripts.append(run.to_dict())
        failed = [k for k, v in s["checks"].items() if not v]
        print(f"{'PASS' if s['pass'] else 'FAIL'} {case['id']:<26} turns={s['turns']:<2} "
              f"{s['seconds']:>6}s" + (f"  failed={failed}" if failed else "")
              + (f" ungrounded={s['ungrounded']}" if s["ungrounded"] else ""))
    summary = summarize(scored, provider, model)
    report = a.report or Path(f"reports/agent_eval_{provider}_{model.replace(':', '-')}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"summary": summary, "cases": scored,
                                  "transcripts": transcripts}, indent=2))
    print(json.dumps(summary, indent=2))
    if a.check_only and summary["passed"] != summary["cases"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
