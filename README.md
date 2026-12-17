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
4. LLM design agent: a written requirement goes in, the agent proposes designs, the solver
   verifies them and a human approves.
5. Time-domain view: eye diagram and crosstalk-induced jitter at the target data rate.

## License

MIT
