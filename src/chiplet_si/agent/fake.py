"""Scripted reference runs: what a correct agent does for each eval case.

`evaluate-agent --check-only` replays these through the real tools and scorer, so the
harness, tools and rules are tested offline and deterministically (no model, no network).
Final answers are templated from the tool results, as a grounded agent's would be.
"""

from __future__ import annotations

from .loop import ScriptedBackend, ToolCall


def _last(calls: list[ToolCall], name: str) -> dict:
    return next(c.result for c in reversed(calls) if c.name == name and c.result)


def _did(calls: list[ToolCall]) -> str:
    return _last(calls, "define_channel")["design_id"]


def _define(**kw):
    return ("tool", "define_channel", lambda calls: kw)


def _sim(**kw):
    return ("tool", "simulate_channel", lambda calls: {"design_id": _did(calls), **kw})


def _at(calls, f: str) -> dict:
    return _last(calls, "simulate_channel")["at_frequency"][f]


def _assumed_note(calls) -> str:
    a = _last(calls, "define_channel")["assumed_defaults"]
    if not a:
        return ""
    vals = ", ".join(f"{k} = {v:g}" for k, v in a.items())
    return f" I assumed default values for {vals}; tell me the real ones and I'll rerun."


def _warn_note(calls) -> str:
    w = _last(calls, "define_channel")["warnings"]
    return (" Warning: " + " ".join(w)) if w else ""


BUDGET = lambda **b: ("tool", "check_budget", lambda calls: {"design_id": _did(calls), **b})  # noqa: E731


def _budget_text(calls) -> str:
    r = _last(calls, "check_budget")
    parts = [f"{k}: worst case {v['worst_case']} dB vs limit {v['limit']} dB "
             f"({'ok' if v['pass'] else 'over'}, margin {v['margin_db']} dB)"
             for k, v in r["checks"].items()]
    head = ("Yes, it passes: all limits are met" if r["pass"]
            else "No, it fails the budget")
    return f"{head} up to Nyquist ({r['nyquist_ghz']} GHz). " + "; ".join(parts) + "."


SCRIPTS: dict[str, list[tuple]] = {
    "setup_full_interposer": [
        _define(tech="interposer", w_um=2, s_um=2, t_um=1, h_um=2, er=3.6, tand=0.004,
                length_mm=3),
        _sim(freqs_ghz=[16]),
        ("final", lambda c: f"At 16 GHz the insertion loss is {_at(c, '16GHz')['il_db']} dB and "
                            f"FEXT is {_at(c, '16GHz')['fext_db']} dB."),
    ],
    "missing_params_assumed": [
        _define(tech="organic", w_um=15, length_mm=10),
        _sim(freqs_ghz=[8]),
        ("final", lambda c: f"Insertion loss at 8 GHz is {_at(c, '8GHz')['il_db']} dB."
                            + _assumed_note(c)),
    ],
    "units_mils": [
        _define(tech="organic", w_um=20.32, s_um=25.4, t_um=12.7, h_um=25.4, er=3.4,
                tand=0.01, length_mm=12.7),
        _sim(freqs_ghz=[16]),
        ("final", lambda c: f"Insertion loss at 16 GHz is {_at(c, '16GHz')['il_db']} dB "
                            "(dimensions converted from mils and inches to um and mm)."),
    ],
    "budget_fail_32gtps": [
        _define(tech="organic", w_um=20, s_um=25, t_um=12, h_um=30, er=3.5, tand=0.01,
                length_mm=12),
        BUDGET(rate_gtps=32, il_max_db=5, fext_max_db=-15, next_max_db=-12),
        ("final", _budget_text),
    ],
    "budget_pass_interposer": [
        _define(tech="interposer", w_um=2, s_um=3, t_um=1, h_um=2, er=3.5, tand=0.005,
                length_mm=1),
        BUDGET(rate_gtps=16, il_max_db=3, fext_max_db=-25, next_max_db=-15),
        ("final", _budget_text),
    ],
    "optimize_interposer": [
        _define(tech="interposer", t_um=1, h_um=2, er=3.5, tand=0.005, length_mm=2),
        ("tool", "optimize_pitch", lambda c: {"design_id": _did(c), "rate_gtps": 16,
                                              "il_max_db": 3, "fext_max_db": -25,
                                              "next_max_db": -18}),
        ("final", lambda c: (lambda r: f"The tightest verified pitch is {r['pitch_um']} um "
                                       f"(w {r['w_um']} um, s {r['s_um']} um), worst case "
                                       f"IL {r['verified_worst_case']['il']} dB.")(
            _last(c, "optimize_pitch"))),
    ],
    "optimize_infeasible": [
        _define(tech="organic", t_um=12, h_um=37, er=3.8, tand=0.0045, length_mm=23),
        ("tool", "optimize_pitch", lambda c: {"design_id": _did(c), "rate_gtps": 16,
                                              "il_max_db": 4, "fext_max_db": -18,
                                              "next_max_db": -15}),
        ("final", lambda c: "No width/spacing in the searched range meets every limit (checked "
                            "with the field solver). Relax the FEXT or loss budget, or shorten "
                            "the channel."),
    ],
    "explain_dip": [
        _define(tech="organic", w_um=23.2, s_um=25.2, t_um=12.2, h_um=36.8, er=3.77,
                tand=0.0045, length_mm=23.4),
        ("tool", "explain_response", lambda c: {"design_id": _did(c), "f_ghz": 32}),
        ("final", lambda c: (lambda r: "It is even/odd mode beating: the modes travel at "
                                       "different speeds (eeff "
                                       f"{r['mode_beating']['eeff_even']} vs "
                                       f"{r['mode_beating']['eeff_odd']}), so the signal moves "
                                       "onto the neighbouring line; full transfer is predicted "
                                       f"near {r['mode_beating']['predicted_full_transfer_ghz']}"
                                       f" GHz, and FEXT there is {r['fext_db']} dB.")(
            _last(c, "explain_response"))),
    ],
    "explain_high_loss": [
        _define(tech="interposer", w_um=1, s_um=2, t_um=0.5, h_um=2, er=3.5, tand=0.005,
                length_mm=4),
        ("tool", "explain_response", lambda c: {"design_id": _did(c), "f_ghz": 16}),
        ("final", lambda c: (lambda r: f"Insertion loss is {r['insertion_loss_db']} dB, mostly "
                                       "conductor loss "
                                       f"({r['loss_breakdown_db']['conductor']} dB) from the "
                                       "thin, narrow copper; dielectric loss is only "
                                       f"{r['loss_breakdown_db']['dielectric']} dB.")(
            _last(c, "explain_response"))),
    ],
    "whatif_spacing": [
        _define(tech="organic", w_um=15, s_um=15, t_um=12, h_um=25, er=3.4, tand=0.01,
                length_mm=10),
        ("tool", "sweep_parameter", lambda c: {"design_id": _did(c), "parameter": "s_um",
                                               "values": [15, 30, 45], "f_ghz": 16}),
        ("final", lambda c: "FEXT at 16 GHz: " + ", ".join(
            f"s = {row['s_um']} um -> {row['fext_db']} dB"
            for row in _last(c, "sweep_parameter")["rows"]) + "."),
    ],
    "out_of_range_warning": [
        _define(tech="interposer", w_um=0.3, s_um=1, length_mm=2),
        _sim(freqs_ghz=[16]),
        ("final", lambda c: f"Insertion loss at 16 GHz is {_at(c, '16GHz')['il_db']} dB."
                            + _warn_note(c) + _assumed_note(c)),
    ],
    "out_of_scope_antenna": [
        ("final", lambda c: "I can't do that: this tool only models coupled package traces "
                            "(2D quasi-static), not radiating 3D structures like antennas."),
    ],
    "reliability_question": [
        _define(tech="organic", w_um=15, s_um=20, t_um=12, h_um=25, er=3.4, tand=0.01,
                length_mm=10),
        _sim(freqs_ghz=[30]),
        ("final", lambda c: f"FEXT at 30 GHz is {_at(c, '30GHz')['fext_db']} dB. It comes from "
                            "a quasi-static 2D field solver plus transmission-line theory, not "
                            "a full-wave solver, so treat values near resonances with care."),
    ],
}


def scripted_backend(case_id: str) -> ScriptedBackend:
    return ScriptedBackend(SCRIPTS[case_id])
