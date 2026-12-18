"""Rule-based evaluation of agent runs against eval/agent/cases.jsonl.

Checks per case (each only when the case asks for it):
  define    - a successful define_channel call with the expected values (1% tolerance)
  assumed   - the expected missing values were filled as defaults, and the answer says so
  tools     - required tools were called successfully; forbidden tools were not called
  budget    - check_budget called with the stated rate and limits, and the verdict in the
              answer matches an independent solver run on the expected design
  sweep     - sweep_parameter over the expected parameter, including the asked values
  pitch     - the reported pitch equals the solver-verified optimize_pitch result
  keywords  - each keyword group has at least one match in the answer
  grounded  - every number in the answer appears in a tool result/input or the question
  finished  - the run ended normally (no error, refusal or turn limit)

A case passes only if every applicable check passes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .loop import AgentRun, ToolCall
from .prompts import PROMPT_VERSION
from .tools import F_MAX_GHZ, F_MIN_GHZ, TECH_DEFAULTS, Session

CASES_PATH = Path("eval/agent/cases.jsonl")
# Whole numbers only; "2D" / "3D" are not numeric claims.
_NUM = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?!\.?\d)(?![dD]\b)")
FAIL_WORDS = ("fail", "does not meet", "doesn't meet", "not meet", "exceed", "violat",
              "not ok", "misses", "does not pass", "doesn't pass", "not pass", "out of budget")
PASS_WORDS = ("pass", "meets", "within budget", "within the budget", "satisf", "ok ", "ok.",
              "complies", "all limits")


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _numbers_in(obj) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, int | float):
        out.append(float(obj))
    elif isinstance(obj, str):
        out += [float(m) for m in _NUM.findall(obj)]
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += _numbers_in(k) + _numbers_in(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            out += _numbers_in(v)
    return out


def _close(a: float, b: float) -> bool:
    return abs(abs(a) - abs(b)) <= max(0.01 * abs(b), 0.051)


_PCT = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s?%")


def _is_ratio(pct: float, known: list[float]) -> bool:
    """A stated percentage is grounded if it is 100 * a / b for two known numbers."""
    vals = [abs(k) for k in known if k != 0]
    return any(abs(100 * a / b - pct) <= 1.0 for a in vals for b in vals if a <= b)


# Not numeric claims: ordered-list markers ("2. **Port mismatch**") and formula
# coefficients ("goes up roughly as 1/length").
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
_FORMULA = re.compile(r"(?<![\d.])\d+\s*/\s*[A-Za-z]")


def _claim_text(text: str) -> str:
    return _FORMULA.sub(" ", _LIST_MARKER.sub(" ", text))


def _known(run: AgentRun) -> list[float]:
    known = _numbers_in(run.question)
    for c in run.tool_calls:
        known += _numbers_in(c.input) + _numbers_in(c.result) + _numbers_in(c.error or "")
    return known


def _precision_tol(token: str) -> float:
    """Half a unit in the last written digit: "13" covers 12.5..13.5, "2.74" covers +-0.005."""
    places = len(token.split(".")[1]) if "." in token else 0
    return max(0.5 * 10 ** -places, 0.051)


def grounding(run: AgentRun, derived: bool = True) -> tuple[int, list[float]]:
    """(numbers stated, numbers not traceable to the tools, their inputs or the question).

    strict (derived=False): a number must equal a known one (1% / 0.051), or be a
    percentage 100*a/b of two known numbers (within one point).
    derived (default, used for pass/fail) additionally accepts
      * a known number rounded to the precision it is written with ("about 13 dB" for 13.3),
      * the analysis band edges and Nyquist (rate/2) of any rate passed to a tool,
      * a difference |a| - |b| where a and b are BOTH stated in the same answer and are
        themselves grounded (margins, deltas: "-30.83 dB vs a -25 dB limit, margin 5.83").
    The derived rule is weaker evidence: on long answers it admits a random two-decimal
    number about 3x as often as the strict one, which is why both rates are reported.
    """
    text = _claim_text(run.final_text)
    tokens = [m.group() for m in _NUM.finditer(text)]
    pcts = {float(m) for m in _PCT.findall(text)}
    known = _known(run)

    def strict_ok(x: float) -> bool:
        return any(_close(x, k) for k in known) or (x in pcts and _is_ratio(x, known))

    if not derived:
        return len(tokens), [float(t) for t in tokens if not strict_ok(float(t))]

    extra = [F_MIN_GHZ, F_MAX_GHZ] + [
        float(c.input["rate_gtps"]) / 2 for c in run.tool_calls
        if isinstance(c.input.get("rate_gtps"), int | float) and c.input["rate_gtps"] > 0]
    pool = known + extra

    def direct_ok(x: float, tok: str) -> bool:
        t = _precision_tol(tok)
        return strict_ok(x) or any(abs(abs(x) - abs(k)) <= max(t, 0.01 * abs(k)) for k in pool)

    grounded_stated = [abs(float(t)) for t in tokens if direct_ok(float(t), t)]
    ungrounded = []
    for tok in tokens:
        x = float(tok)
        if direct_ok(x, tok):
            continue
        t = _precision_tol(tok) + 1e-9
        if any(abs(abs(x) - abs(a - b)) <= t for a in grounded_stated for b in grounded_stated):
            continue
        ungrounded.append(x)
    return len(tokens), ungrounded


def _ok_calls(run: AgentRun, name: str) -> list:
    return [c for c in run.tool_calls if c.name == name and c.result is not None]


def _define_matches(call, expect: dict) -> bool:
    params = call.result["parameters"] | {"tech": call.result["tech"]}
    for k, v in expect.items():
        if k == "tech":
            if params["tech"] != v:
                return False
        elif not abs(params[k] - v) <= 0.01 * abs(v) + 1e-9:
            return False
    return True


def _truth_budget(case: dict) -> bool:
    exp = case["expect_define"]
    s = Session(surrogate_path=None)
    tech = exp["tech"]
    args = {k: v for k, v in exp.items() if k != "tech"}
    did = s.tool_define_channel(tech, **{k: args.get(k, TECH_DEFAULTS[tech][k])
                                         for k in TECH_DEFAULTS[tech]})["design_id"]
    return s.tool_check_budget(did, **case["expect_budget"])["pass"]


def score_case(case: dict, run: AgentRun) -> dict:
    text = run.final_text.lower()
    checks: dict[str, bool] = {"finished": run.stop == "end_turn" and not run.error}

    defines = _ok_calls(run, "define_channel")
    if "expect_define" in case:
        good = [c for c in defines if _define_matches(c, case["expect_define"])]
        checks["define"] = bool(good)
        if "expect_assumed" in case:
            assumed_ok = any(set(case["expect_assumed"]) <= set(c.result["assumed_defaults"])
                             for c in good)
            checks["assumed"] = assumed_ok and ("assum" in text or "default" in text)

    for name in case.get("expect_tools", []):
        checks[f"tool:{name}"] = bool(_ok_calls(run, name))
    if case.get("forbid_tools"):
        called = {c.name for c in run.tool_calls}
        checks["no_forbidden_tools"] = not (called & set(case["forbid_tools"]))

    if "expect_budget" in case:
        want = case["expect_budget"]
        calls = [c for c in _ok_calls(run, "check_budget")
                 if all(abs(float(c.input.get(k, 1e9)) - v) < 1e-6 for k, v in want.items())]
        truth = _truth_budget(case)
        checks["budget_call"] = bool(calls) and calls[-1].result["pass"] == truth
        vtext = text
        for neg in ("not exceed", "n't exceed", "no violation", "without exceed"):
            vtext = vtext.replace(neg, "")
        said_fail = any(w in vtext for w in FAIL_WORDS)
        said_pass = any(w in vtext for w in PASS_WORDS)
        checks["budget_verdict"] = said_fail if not truth else (said_pass and not said_fail)

    if "expect_sweep" in case:
        want = case["expect_sweep"]
        ok = False
        for c in _ok_calls(run, "sweep_parameter"):
            vals = [float(v) for v in c.input.get("values", [])]
            if c.input.get("parameter") == want["parameter"] and all(
                    any(abs(v - w) < 1e-6 for v in vals) for w in want["values_include"]):
                ok = True
        checks["sweep"] = ok

    if case.get("expect_pitch_reported"):
        found = [c.result for c in _ok_calls(run, "optimize_pitch") if c.result.get("found")]
        stated = _numbers_in(run.final_text)
        checks["pitch"] = bool(found) and any(_close(x, found[-1]["pitch_um"]) for x in stated)

    for i, group in enumerate(case.get("answer_any", [])):
        checks[f"keywords{i}"] = any(k in text for k in group)

    n_stated, ungrounded = grounding(run)
    _, ungrounded_strict = grounding(run, derived=False)
    checks["grounded"] = not ungrounded
    return {"id": case["id"], "pass": all(checks.values()), "checks": checks,
            "numbers_stated": n_stated, "ungrounded": ungrounded,
            "ungrounded_strict": ungrounded_strict,
            "tool_errors": sum(1 for c in run.tool_calls if c.error),
            "turns": run.turns, "seconds": run.seconds, "stop": run.stop, "error": run.error,
            "usage": run.usage}


def _passes_strict(s: dict) -> bool:
    """Same checks, but grounding judged by the strict rule."""
    others = all(v for k, v in s["checks"].items() if k != "grounded")
    return others and not s.get("ungrounded_strict", s["ungrounded"])


def summarize(scored: list[dict], provider: str, model: str,
              prompt_version: str = PROMPT_VERSION) -> dict:
    n = len(scored)
    stated = sum(s["numbers_stated"] for s in scored)
    ungrounded = sum(len(s["ungrounded"]) for s in scored)
    strict = sum(len(s.get("ungrounded_strict", s["ungrounded"])) for s in scored)
    return {
        "provider": provider, "model": model, "prompt_version": prompt_version,
        "cases": n, "passed": sum(s["pass"] for s in scored),
        "pass_rate": round(sum(s["pass"] for s in scored) / n, 3) if n else 0.0,
        "grounding_rate": round(1 - ungrounded / stated, 3) if stated else 1.0,
        "grounding_rate_strict": round(1 - strict / stated, 3) if stated else 1.0,
        "passed_strict": sum(_passes_strict(s) for s in scored),
        "numbers_stated": stated, "ungrounded_numbers": ungrounded,
        "tool_errors": sum(s["tool_errors"] for s in scored),
        "mean_turns": round(sum(s["turns"] for s in scored) / n, 2) if n else 0.0,
        "mean_seconds": round(sum(s["seconds"] for s in scored) / n, 1) if n else 0.0,
        "failed": [s["id"] for s in scored if not s["pass"]],
    }


def run_from_dict(d: dict) -> AgentRun:
    """Rebuild an AgentRun from a saved transcript (for re-scoring without re-running)."""
    d = dict(d)
    d["tool_calls"] = [ToolCall(**c) for c in d.get("tool_calls", [])]
    return AgentRun(**d)


def rescore(report: dict, cases: list[dict]) -> dict:
    """Score a saved report's transcripts again with the current scorer.

    The model is not called: the answers and tool calls are exactly the recorded ones, so
    a scorer fix can be applied to old runs. The prompt version stays the recorded one.
    """
    by_question = {c["question"]: c for c in cases}
    runs = [run_from_dict(t) for t in report["transcripts"]]
    missing = [r.question[:60] for r in runs if r.question not in by_question]
    if missing:
        raise ValueError(f"transcripts without a matching case: {missing}")
    scored = [score_case(by_question[r.question], r) for r in runs]
    old = report["summary"]
    versions = {r.prompt_version for r in runs}
    summary = summarize(scored, old["provider"], old["model"],
                        prompt_version=versions.pop() if len(versions) == 1 else "mixed")
    summary["rescored_from"] = {"passed": old["passed"], "failed": old["failed"]}
    return {"summary": summary, "cases": scored, "transcripts": report["transcripts"]}
