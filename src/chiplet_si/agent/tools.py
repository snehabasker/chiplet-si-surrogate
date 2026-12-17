"""Tools the simulation assistant can call: thin, validated wrappers over the solver.

Every tool returns a JSON-serialisable dict. Bad input raises ``ToolError`` with a message
the model can act on (it is returned as an error tool result, never swallowed). Tools only
compute; nothing here changes a design the user owns, so there is nothing to approve.

Units at this boundary are the ones engineers type: micrometres, millimetres, GHz, GT/s, dB.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..channel import DEFAULT_FREQS, simulate
from ..geometry import MM, TECH_RANGES, UM, CoupledMicrostrip
from ..optimize import Scenario, band_metrics, solver_grid_search, surrogate_search
from ..xsection import C0

F_MIN_GHZ, F_MAX_GHZ = DEFAULT_FREQS[0] / 1e9, DEFAULT_FREQS[-1] / 1e9

# Representative mid-range values per technology, used only when the user leaves a value
# out, and always reported back as an assumption. Not taken from any foundry PDK.
TECH_DEFAULTS = {
    "interposer": {"w_um": 2.0, "s_um": 2.0, "t_um": 1.0, "h_um": 2.0, "er": 3.5,
                   "tand": 0.005, "length_mm": 2.0},
    "organic": {"w_um": 15.0, "s_um": 20.0, "t_um": 12.0, "h_um": 25.0, "er": 3.4,
                "tand": 0.01, "length_mm": 10.0},
}
PARAMS = ("w_um", "s_um", "t_um", "h_um", "er", "tand", "length_mm")
_SCALE = {"w_um": UM, "s_um": UM, "t_um": UM, "h_um": UM, "er": 1.0, "tand": 1.0,
          "length_mm": MM}
_FIELD = {"w_um": "w", "s_um": "s", "t_um": "t", "h_um": "h", "er": "er", "tand": "tand",
          "length_mm": "length"}


class ToolError(Exception):
    """Invalid tool input; the message goes back to the model as an error result."""


def _r(x: float, sig: int = 4) -> float:
    x = float(x)
    if x == 0 or not np.isfinite(x):
        return x
    return float(f"{x:.{sig}g}")


@dataclass
class DesignRecord:
    tech: str
    design: CoupledMicrostrip
    values: dict[str, float]
    assumed: dict[str, float]
    warnings: list[str]


@dataclass
class Session:
    """Per-conversation state: designs the model has defined, by id."""

    surrogate_path: Path | None = Path("data/surrogate.pt")
    designs: dict[str, DesignRecord] = field(default_factory=dict)
    solver_calls: int = 0
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))

    # ---- dispatch -------------------------------------------------------------------
    def dispatch(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            raise ToolError(f"unknown tool {name!r}")
        try:
            return fn(**(args or {}))
        except TypeError as e:  # wrong / missing argument names
            raise ToolError(f"bad arguments for {name}: {e}") from e

    def _design(self, design_id: str) -> DesignRecord:
        if design_id not in self.designs:
            known = ", ".join(self.designs) or "none yet"
            raise ToolError(f"unknown design_id {design_id!r} (defined: {known}); "
                            "call define_channel first")
        return self.designs[design_id]

    def _register(self, rec: DesignRecord) -> str:
        did = f"D{next(self._ids)}"
        self.designs[did] = rec
        return did

    def _simulate(self, g: CoupledMicrostrip, freqs=DEFAULT_FREQS):
        self.solver_calls += 1
        return simulate(g, np.asarray(freqs, dtype=float))

    # ---- tools ----------------------------------------------------------------------
    def tool_define_channel(self, tech: str, **given) -> dict:
        if tech not in TECH_DEFAULTS:
            raise ToolError(f"tech must be one of {sorted(TECH_DEFAULTS)}, got {tech!r}")
        unknown = set(given) - set(PARAMS)
        if unknown:
            raise ToolError(f"unknown parameters {sorted(unknown)}; allowed: {list(PARAMS)}")
        values, assumed = {}, {}
        for p in PARAMS:
            v = given.get(p)
            if v is None:
                values[p] = assumed[p] = TECH_DEFAULTS[tech][p]
            else:
                try:
                    values[p] = float(v)
                except (TypeError, ValueError) as e:
                    raise ToolError(f"{p} must be a number, got {v!r}") from e
        try:
            g = CoupledMicrostrip(**{_FIELD[p]: values[p] * _SCALE[p] for p in PARAMS})
        except ValueError as e:
            raise ToolError(f"invalid geometry: {e}") from e

        warnings = []
        for p in PARAMS:
            lo, hi = TECH_RANGES[tech][_FIELD[p]]
            lo, hi = lo / _SCALE[p], hi / _SCALE[p]
            if not lo <= values[p] <= hi:
                warnings.append(
                    f"{p}={values[p]:g} is outside the validated {tech} range "
                    f"[{_r(lo)}, {_r(hi)}]: the field solver still applies, but the surrogate "
                    "and optimize_pitch were not trained there")
        # Quasi-static validity: cross-section small against the shortest wavelength.
        span = 2 * g.w + g.s + g.h
        lam_min = C0 / (DEFAULT_FREQS[-1] * np.sqrt(g.er))
        if span > lam_min / 10:
            warnings.append(
                f"cross-section ({span / UM:.0f} um) is not << wavelength at 40 GHz "
                f"({lam_min / UM:.0f} um): the quasi-TEM model loses accuracy at the top of "
                "the band")
        did = self._register(DesignRecord(tech, g, values, assumed, warnings))
        return {"design_id": did, "tech": tech, "parameters": values,
                "assumed_defaults": assumed, "warnings": warnings}

    def _freqs(self, rate_gtps, freqs_ghz) -> tuple[list[float], float | None]:
        nyq = None
        if rate_gtps is not None:
            if float(rate_gtps) <= 0:
                raise ToolError("rate_gtps is optional: omit it when no data rate was given "
                                "(pass freqs_ghz for specific frequencies)")
            if not float(rate_gtps) <= 2 * F_MAX_GHZ:
                raise ToolError(f"rate_gtps must be in (0, {2 * F_MAX_GHZ:g}] (Nyquist <= "
                                f"{F_MAX_GHZ:g} GHz)")
            nyq = float(rate_gtps) / 2
        fs = list(freqs_ghz) if freqs_ghz else ([nyq] if nyq else [8.0, 16.0, 32.0])
        for f in fs:
            if not F_MIN_GHZ <= float(f) <= F_MAX_GHZ:
                raise ToolError(f"frequency {f} GHz outside the simulated band "
                                f"[{F_MIN_GHZ:g}, {F_MAX_GHZ:g}] GHz")
        return [float(f) for f in fs], nyq

    def tool_simulate_channel(self, design_id: str, rate_gtps: float | None = None,
                              freqs_ghz: list[float] | None = None) -> dict:
        rec = self._design(design_id)
        fs, nyq = self._freqs(rate_gtps, freqs_ghz)
        r = self._simulate(rec.design)
        out = {
            "design_id": design_id,
            "z_even_ohm": _r(r.z_even), "z_odd_ohm": _r(r.z_odd),
            "eeff_even": _r(r.eeff_even), "eeff_odd": _r(r.eeff_odd),
            "reference_impedance_ohm": 50.0,
            "at_frequency": {f"{f:g}GHz": {k: _r(v) for k, v in r.at(f * 1e9).items()}
                             for f in fs},
            "sign_convention": "il_db and rl_db are positive losses; next_db and fext_db "
                               "are coupling levels (more negative = less crosstalk)",
        }
        if nyq is not None:
            m = band_metrics(r.il_db, r.fext_db, r.next_db, r.freqs, nyq * 1e9)
            out["worst_case_up_to_nyquist"] = {"nyquist_ghz": nyq, "il_db": _r(m[0]),
                                               "fext_db": _r(m[1]), "next_db": _r(m[2])}
        if rec.warnings:
            out["warnings"] = rec.warnings
        return out

    def tool_check_budget(self, design_id: str, rate_gtps: float, il_max_db: float,
                          fext_max_db: float, next_max_db: float) -> dict:
        rec = self._design(design_id)
        _, nyq = self._freqs(rate_gtps, None)
        r = self._simulate(rec.design)
        m = band_metrics(r.il_db, r.fext_db, r.next_db, r.freqs, nyq * 1e9)
        limits = {"il_db": float(il_max_db), "fext_db": float(fext_max_db),
                  "next_db": float(next_max_db)}
        checks = {}
        for (name, lim), val in zip(limits.items(), m, strict=True):
            checks[name] = {"worst_case": _r(val), "limit": lim, "pass": bool(val <= lim),
                            "margin_db": _r(lim - val)}
        return {"design_id": design_id, "nyquist_ghz": nyq,
                "evaluated": "worst case over 0.25 GHz .. Nyquist", "checks": checks,
                "pass": all(c["pass"] for c in checks.values())}

    def tool_optimize_pitch(self, design_id: str, rate_gtps: float, il_max_db: float,
                            fext_max_db: float, next_max_db: float) -> dict:
        """Densest (w, s) for the design's stackup and length; returns verified designs only."""
        rec = self._design(design_id)
        _, nyq = self._freqs(rate_gtps, None)
        g = rec.design
        sc = Scenario(tech=rec.tech, t=g.t, h=g.h, er=g.er, tand=g.tand, length=g.length,
                      rate_gtps=2 * nyq, il_max_db=float(il_max_db),
                      fext_max_db=float(fext_max_db), next_max_db=float(next_max_db))
        model = None
        if self.surrogate_path is not None and Path(self.surrogate_path).exists():
            try:
                from ..surrogate import MLPSurrogate

                model = MLPSurrogate.load(Path(self.surrogate_path))
            except ImportError:  # torch not installed: fall back to the solver grid
                model = None
        calls = 0
        out = None
        if model is not None:
            out = surrogate_search(sc, model, n_grid=120, max_verify=8)
            calls += out.solver_calls
            method = "surrogate-guided search, every candidate re-simulated with the solver"
        if out is None or not out.found:
            # A surrogate "nothing feasible" is a prediction; confirm it with the solver.
            out = solver_grid_search(sc, n_grid=12)
            calls += out.solver_calls
            method = ("field-solver grid search (12 x 12)" if model is None else
                      "surrogate found no verified design; confirmed by a 12 x 12 "
                      "field-solver grid")
        self.solver_calls += calls
        if not out.found:
            return {"found": False, "method": method, "solver_calls": calls,
                    "note": "no design in the searched w/s range met every limit (checked "
                            "with the field solver); relax a budget, shorten the channel or "
                            "change the stackup"}
        values = dict(rec.values, w_um=_r(out.w / UM), s_um=_r(out.s / UM))
        new = DesignRecord(rec.tech, replace(g, w=out.w, s=out.s), values, {}, [])
        did = self._register(new)
        return {"found": True, "design_id": did, "w_um": values["w_um"],
                "s_um": values["s_um"], "pitch_um": _r(out.pitch / UM),
                "verified_worst_case": {k: _r(v) for k, v in out.metrics.items()},
                "limits": {"il_db": il_max_db, "fext_db": fext_max_db,
                           "next_db": next_max_db},
                "method": method, "solver_calls": calls}

    def tool_explain_response(self, design_id: str, f_ghz: float) -> dict:
        """Physics behind the response at one frequency, from counterfactual simulations."""
        rec = self._design(design_id)
        (f,), _ = self._freqs(None, [f_ghz])
        g = rec.design
        fv = np.array([f * 1e9])
        base = self._simulate(g, fv)
        no_diel = self._simulate(replace(g, tand=0.0), fv)
        no_cond = self._simulate(replace(g, sigma=g.sigma * 1e9), fv)
        lossless = self._simulate(replace(g, tand=0.0, sigma=g.sigma * 1e9), fv)
        il = float(base.il_db[0])
        se, so = np.sqrt(base.eeff_even), np.sqrt(base.eeff_odd)
        beat = C0 / (2 * g.length * (se - so)) / 1e9 if se > so else float("inf")
        z_se = 0.5 * (base.z_even + base.z_odd)
        spacing = C0 / (2 * g.length * 0.5 * (se + so)) / 1e9
        return {
            "design_id": design_id, "f_ghz": f,
            "insertion_loss_db": _r(il),
            "loss_breakdown_db": {
                "conductor": _r(il - float(no_cond.il_db[0])),
                "dielectric": _r(il - float(no_diel.il_db[0])),
                "mismatch_and_coupling_without_any_loss": _r(float(lossless.il_db[0])),
                "method": "each share = IL minus IL re-simulated with that loss removed; "
                          "shares interact, so they need not add up exactly",
            },
            "mode_beating": {
                "eeff_even": _r(base.eeff_even), "eeff_odd": _r(base.eeff_odd),
                "predicted_full_transfer_ghz": _r(beat),
                "explanation": "even and odd modes travel at different speeds in microstrip; "
                               "near the predicted frequency the signal moves onto the "
                               "neighbouring line (thru dips, FEXT peaks). Closed-form "
                               "estimate, ignores loss and mismatch.",
            },
            "reflections": {
                "z_even_ohm": _r(base.z_even), "z_odd_ohm": _r(base.z_odd),
                "approx_single_ended_z_ohm": _r(z_se), "reference_impedance_ohm": 50.0,
                "ripple_period_ghz": _r(spacing),
                "explanation": "mismatch to 50 ohm makes a standing-wave ripple whose "
                               "period is set by the electrical length",
            },
            "fext_db": _r(float(base.fext_db[0])), "next_db": _r(float(base.next_db[0])),
        }

    def tool_sweep_parameter(self, design_id: str, parameter: str, values: list[float],
                             f_ghz: float) -> dict:
        rec = self._design(design_id)
        if parameter not in PARAMS:
            raise ToolError(f"parameter must be one of {list(PARAMS)}")
        if not values or len(values) > 12:
            raise ToolError("give between 1 and 12 values")
        (f,), _ = self._freqs(None, [f_ghz])
        rows = []
        for v in values:
            try:
                g = replace(rec.design, **{_FIELD[parameter]: float(v) * _SCALE[parameter]})
            except ValueError as e:
                raise ToolError(f"{parameter}={v}: {e}") from e
            r = self._simulate(g, np.array([f * 1e9]))
            rows.append({parameter: v, "il_db": _r(r.il_db[0]), "fext_db": _r(r.fext_db[0]),
                         "next_db": _r(r.next_db[0]), "z_odd_ohm": _r(r.z_odd)})
        return {"design_id": design_id, "f_ghz": f, "rows": rows,
                "held_fixed": {p: rec.values[p] for p in PARAMS if p != parameter}}
