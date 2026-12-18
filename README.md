# chiplet-si-surrogate

[![CI](https://github.com/snehabasker/chiplet-si-surrogate/actions/workflows/ci.yml/badge.svg)](https://github.com/snehabasker/chiplet-si-surrogate/actions/workflows/ci.yml)

AI-accelerated signal-integrity design of chiplet die-to-die interconnects.

A field solver computes S-parameters for coupled package traces. A neural surrogate learns
them. An optimizer then finds the densest routing that meets a loss and crosstalk budget,
and **every design it returns has been re-simulated with the solver**. The surrogate
proposes; the physics decides.

```
geometry ──► 2D field solver ──► RLGC(f) ──► MTL ──► 4-port S-parameters
 (w,s,t,h,εr,tanδ,len)   C, L matrices    Djordjevic-Sarkar      IL / NEXT / FEXT / RL
                                          + skin effect
            sweep 4,000 designs ──► MLP surrogate ──► inverse design ──► solver verification
```

## Results (v0.1)

**Dataset:** 4,000 designs (2,000 silicon interposer, 2,000 organic substrate), 0.25–40 GHz,
split 70/15/15. Every design is reciprocal and passive (max singular value 0.999999). The
sweep runs in 31 s on 15 CPU workers.

**Surrogate:** test-split error in dB, written as mean / 95th percentile. Model settings
were chosen on the validation split only.

| | Thru (IL) | FEXT | NEXT | Return loss |
|---|---|---|---|---|
| MLP, interposer | **0.02 / 0.05** | 0.25 / 0.79 | 0.08 / 0.24 | 0.08 / 0.24 |
| MLP, organic | **0.10 / 0.38** | 0.22 / 0.66 | 0.90 / 3.89 | 0.65 / 2.67 |
| k-NN baseline, organic | 0.78 / 3.02 | 1.57 / 4.60 | 3.61 / 10.96 | 3.23 / 9.42 |

Overall test MAE is 0.29 dB for the MLP and 1.98 dB for k-NN. Training takes about 60 s on an RTX 5050.

**Where the surrogate fails:** the largest errors (tens of dB) all sit on sharp nulls.
Two kinds appear:

- Reflection ripple from the 50 Ω mismatch.
- Even/odd **mode beating**: in microstrip the two modes travel at different speeds, so on
  long organic lines the signal moves fully onto the neighbouring trace.

The worst test case has a thru null at 32.5 GHz with FEXT at −4 dB at that frequency. The
closed-form beat-length estimate predicts 30.7 GHz, and refining the mesh moves the null
only to 32.3 GHz. So these are real physics that the MLP smooths over, which is why
nothing is accepted without re-simulation.

**Inverse design:** minimise pitch (w + s) subject to worst-case IL, FEXT and NEXT up to
Nyquist. The test uses 30 random scenarios with a random stackup, length and data rate
(8–32 GT/s), and with example budgets inside the ranges in `EXAMPLE_BUDGETS`.

| | Surrogate-guided | Solver grid (30×30) |
|---|---|---|
| Feasible scenarios solved | 28 / 28 | 28 / 30 (2 infeasible) |
| Solver calls per scenario | **1.6** (first candidate passes in 63%) | 900 |
| Wall time per scenario | **0.37 s** | 6.6 s on 15 cores |
| Pitch relative to grid optimum | median 0.99, worst 1.005 | 1 |

The surrogate scores a finer 150×150 grid, so a ratio below 1 partly reflects grid
resolution. All scenarios fall inside the training ranges.

## Simulation assistant (LLM agent, v0.2)

`chiplet-si agent "<question>"` lets an LLM drive the solver through six tools:
`define_channel`, `simulate_channel`, `check_budget`, `optimize_pitch`, `explain_response`,
`sweep_parameter`. Its prompt and tools enforce these rules:

- Every number in an answer must come from a tool result.
- The agent passes only the values the user stated. Every default the tools fill in comes
  back as `assumed_defaults` and must be named in the answer.
- Out-of-range geometry produces warnings.
- `optimize_pitch` returns only designs the solver has re-verified. "Infeasible" is
  confirmed by a solver grid, not taken from the surrogate.
- "Why" questions are answered by counterfactual re-simulation: loss is split into
  dielectric and conductor parts with each turned off in turn, and the predicted
  even/odd-mode full-transfer frequency is compared with the reported FEXT peak.

The loop is a plain tool-use loop with three backends behind one `AgentRun` record:

- Claude: Messages API, `claude-opus-5-5`, effort `medium`, server-side refusal fallback.
- Local models: Ollama native tool calling.
- A scripted backend that replays reference tool calls.

The tools are the local solver running in-process, so a hosted agent runtime would add
nothing here. A plain loop also lets the eval replay runs offline and deterministically.

### Evaluation (`eval/agent/cases.jsonl`, 13 cases)

The cases cover:

- full and partial specs, including assumed defaults and unit conversion (mils);
- budget pass/fail, where the truth comes from an independent solver run, not from the
  agent;
- optimization, feasible and infeasible;
- "why" questions;
- what-if sweeps;
- out-of-range warnings;
- two out-of-scope requests that must be declined without tool calls.

The scorer checks tool use, define-parameters (1% tolerance), the budget verdict and
**grounding**: every number in the answer must be traceable to the tools. Two rules
are reported:

- **Strict:** a number must equal a tool result, input or question value, or be a
  percentage of two of them.
- **Derived:** this decides pass/fail. It also accepts:
  - a tool value rounded to the precision it is written with;
  - the band edges, and Nyquist (rate/2);
  - a difference of two numbers that are both stated in the same answer and both
    grounded (margins, deltas).

The derived rule is weaker evidence. On Claude's long answers it would let a random
two-decimal number through 29% of the time, against 10% for the strict rule. That is why
both are shown.

| Run | Prompt | Passed (strict) | Grounding (strict) | Tool errors |
|---|---|---|---|---|
| Scripted reference (`--check-only`, runs in CI) | – | 13/13 (13/13) | 1.00 (1.00) | 0 |
| **Claude Opus 5.5** (effort medium) | v2 | **13/13** (9/13) | 1.00 (0.96) | 0 |
| qwen2.5:7b (local, Ollama) | v1 | 9/13 (9/13) | 0.97 (0.97) | 12 |
| qwen2.5:7b | v2 | 8/13 (8/13) | 0.96 (0.96) | 13 |
| ministral-3:8b (local) | v2 | 5/13 (5/13) | 0.87 (0.87) | 3 |

**Claude Opus 5.5** made no tool errors. Each answer took 11.8 s on average, and the whole
run cost about US$0.74 (120k input and 13k output tokens).

- **First scoring: 7/13.** All six failures were grounding flags, and I read all 18
  flagged numbers. None was invented:
  - 5 were list markers ("2. **Port mismatch**");
  - 1 was a formula ("goes up roughly as 1/length");
  - the rest were correct arithmetic on tool results (a 5.83 dB margin, FEXT deltas
    between sweep points), Nyquist (8 GHz for 16 GT/s) or a rounded value ("about −13 dB"
    for −13.3).
- **Scorer changes after that run.** List markers and formulas are no longer counted, and
  the derived rule was added. This happened after seeing the run, so treat 13/13 as
  "checked by hand", not as a blind score.
- **The local models' scores did not move.** Every number known to be invented still
  fails, including ministral's "0.82 dB / −28.1 dB" (now a regression test).
- **Its explanations are physically right where qwen's was not.** For the 16 GHz loss
  question, Claude ruled out mode beating (predicted only near 239 GHz) and attributed
  6.56 of the 7.73 dB to conductor loss. For the 32 GHz dip, it matched the dip to the
  predicted full transfer at 30.7 GHz, where FEXT is −3.8 dB.

How the small local models fail:

- **ministral-3:8b invents simulation results.** It defined the channel correctly, never
  called the simulator, and answered "IL 0.82 dB, FEXT −28.1 dB". The grounding check
  catches this; a keyword check would not.
- **qwen2.5:7b mis-parses specs.** It invented values for parameters the user did not
  give, converted mils to µm off by 10×, and read "12 µm copper on 37 µm dielectric" as
  w = 12, s = 37. It also passed `rate_gtps = 0`, got the error, and gave up.

**Prompt v2 caveat.** v2 added rules for unit conversion, unstated values and optional
arguments. It fixed two of qwen's failures and broke three others. v2 was written while
looking at these 13 cases, so it is tuned on them, not held out. With a 7–8B model, prompt
edits mostly shuffle which cases fail.

**Scorer limit.** The rule-based scorer missed a wrong physics sentence: a qwen answer
blamed 16 GHz loss on a mode-beating null at 239 GHz, and it passed every check. Rule checks
cannot judge the reasoning, so explanations still need an LLM judge or a human reviewer.

```powershell
uv pip install -e ".[dev,agent]"
chiplet-si agent "Does a 12 mm organic pair, w 20 um, s 25 um, meet IL < 6 dB at 32 GT/s?" --provider ollama
chiplet-si evaluate-agent --check-only            # offline, deterministic (CI)
chiplet-si evaluate-agent --provider ollama --model qwen2.5:7b
chiplet-si evaluate-agent --provider anthropic    # needs Claude credentials
chiplet-si evaluate-agent --rescore reports/agent_eval_ollama_qwen2.5-7b_v1.json  # new scorer, no model calls
```

## How the physics is checked

- **Field solver vs closed form:** single microstrip Z0 agrees with Hammerstad–Jensen
  (with thickness correction) within 1.1% for w/h = 0.3–3 and εr = 3.5–9.8, and the error
  shrinks as the mesh is refined.
- **MTL vs analytic two-port:** a single lossless or lossy line matches the ABCD formula to
  1e-9. A matched lossless line is a pure delay with the right time of flight.
- **Lossless coupled lines conserve energy** (SᴴS = I). Lossy lines are passive and every
  channel is reciprocal.
- **Causality:** dielectric dispersion uses the Djordjevic–Sarkar model, so εr and tanδ
  are not constant over frequency, which would violate Kramers–Kronig. Conductor loss uses
  a causal R_dc·√(1 + jω/ω₀) form. Frequency-dependent C is a first-order expansion in ε,
  which agrees with an exact complex solve to about 1e-6.

## Scope and limitations

- **Quasi-static (quasi-TEM) model.** It is valid when the cross-section is much smaller
  than the wavelength, which holds here (≤ 100 µm against ≥ 4 mm at 40 GHz). It is the
  standard approach in 2D signal-integrity tools, but it is not full-wave. A full-wave
  check (openEMS / CST) is the next milestone.
- Microstrip only, with no top ground (striplines, which are common in interposer RDL, come
  next), no surface roughness, and an approximate skin-effect current distribution.
- Parameter ranges are representative of an interposer RDL and an organic build-up
  substrate, not taken from any foundry PDK.
- Budgets are examples ("UCIe-inspired"), not values from the UCIe specification.

## Usage

```powershell
uv venv .venv --python 3.11
uv pip install -e ".[dev]"
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # or CPU torch

chiplet-si simulate --w 2 --s 2 --t 1 --h 2 --er 3.5 --tand 0.005 --length 2 --at 8 16
chiplet-si sweep --n 2000                 # -> data/sweep.npz (both technologies)
chiplet-si train                          # -> data/surrogate.pt, reports/surrogate.json
chiplet-si benchmark-opt --n 30           # -> reports/inverse_design.json
python -m pytest; python -m ruff check .
```

## Roadmap

1. Full-wave validation of selected designs (openEMS; CST Studio Suite Student Edition).
2. Stripline / embedded RDL cross-sections and microbump transitions.
3. Surrogate inference in C++ (ONNX Runtime), benchmarked against the solver.
4. Agent: an MCP server for the tools, held-out eval cases (the current 13 were used to
   tune prompt and scorer), an LLM judge for explanations, and a human-approval step
   before a design is accepted.
5. Time-domain view: eye diagram and crosstalk-induced jitter at the target data rate.

## License

MIT
