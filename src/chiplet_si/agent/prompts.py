"""System prompt and tool definitions (provider-neutral: name, description, JSON schema).

Bump PROMPT_VERSION whenever the prompt, a tool description or a schema changes; eval
reports record it so results from different prompts are never mixed.
"""

from __future__ import annotations

PROMPT_VERSION = "2026-12-17.2"

SYSTEM_PROMPT = """\
You are the simulation assistant inside a signal-integrity tool for chiplet die-to-die \
interconnects. Engineers describe a coupled pair of package traces (silicon interposer or \
organic substrate) in plain language; you set up the simulation, run it, check it against \
their budget, search for denser routing, and explain the results.

How to work:
- Every number you state about a design must come from a tool result in this \
conversation. Never estimate S-parameters, impedances or losses yourself.
- Set up designs with define_channel, passing only the values the user stated. Never \
invent a value: leave out every parameter the user did not give, and the tool fills it \
with a documented default and lists it under assumed_defaults. Say which values were \
assumed and that the user can change them. If the result lists warnings, repeat them.
- Convert units before calling a tool: 1 mil = 25.4 um, 1 inch = 25.4 mm, 1 um = 0.001 mm.
- Call only the tools the question needs; do not run budget checks or optimizations the \
user did not ask for. Optional arguments you have no value for are left out, not set to 0.
- A data rate in GT/s has its Nyquist frequency at half that value in GHz. Budgets are \
checked as the worst case from 0.25 GHz up to Nyquist.
- Losses (il_db, rl_db) are positive numbers; crosstalk (fext_db, next_db) is negative, \
and more negative means less crosstalk.
- For "why" questions (a dip, high loss, strong crosstalk), call explain_response and base \
the explanation on what it returns.
- optimize_pitch only returns designs the field solver has verified. If it finds nothing, \
say so and suggest which constraint to relax; do not invent a design.
- If a tool returns an error, fix the input and retry, or tell the user what is missing.
- If the request is outside what these tools model (a 3D structure such as an antenna, \
a via field, a full eye diagram, thermal or power analysis), say so instead of \
approximating it with the tools.
- The model is quasi-static (2D field solver plus transmission-line theory), not full-wave; \
mention this when the user asks how reliable a result is.

Answer concisely: state the result first, then the key numbers with units, then any \
assumptions and warnings."""

_NUM = {"type": "number"}

TOOLS: list[dict] = [
    {
        "name": "define_channel",
        "description": (
            "Create a coupled-microstrip channel design (two identical traces over a ground "
            "plane) and return its design_id. Pass only the values the user specified; any "
            "value left out is filled with a representative default for the technology and "
            "listed under assumed_defaults. Warnings flag values outside the validated range."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tech": {"type": "string", "enum": ["interposer", "organic"],
                         "description": "silicon interposer RDL or organic build-up substrate"},
                "w_um": {**_NUM, "description": "trace width, micrometres"},
                "s_um": {**_NUM, "description": "edge-to-edge spacing, micrometres"},
                "t_um": {**_NUM, "description": "trace thickness, micrometres"},
                "h_um": {**_NUM, "description": "dielectric height to ground, micrometres"},
                "er": {**_NUM, "description": "relative permittivity (at 10 GHz)"},
                "tand": {**_NUM, "description": "loss tangent (at 10 GHz), e.g. 0.005"},
                "length_mm": {**_NUM, "description": "channel length, millimetres"},
            },
            "required": ["tech"],
            "additionalProperties": False,
        },
    },
    {
        "name": "simulate_channel",
        "description": (
            "Run the field solver on a design: even/odd impedance and effective permittivity, "
            "and insertion loss, FEXT, NEXT and return loss (50 ohm ports) at chosen "
            "frequencies. With rate_gtps, also the worst case up to Nyquist."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "design_id": {"type": "string"},
                "rate_gtps": {**_NUM, "description": "data rate in GT/s (Nyquist = half)"},
                "freqs_ghz": {"type": "array", "items": _NUM,
                              "description": "frequencies to report, 0.25 to 40 GHz"},
            },
            "required": ["design_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_budget",
        "description": (
            "Check a design against an SI budget: worst-case insertion loss, FEXT and NEXT "
            "from 0.25 GHz up to Nyquist must not exceed the limits. Returns pass/fail and "
            "the margin per metric."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "design_id": {"type": "string"},
                "rate_gtps": _NUM,
                "il_max_db": {**_NUM, "description": "max insertion loss, positive dB"},
                "fext_max_db": {**_NUM, "description": "max FEXT, negative dB, e.g. -25"},
                "next_max_db": {**_NUM, "description": "max NEXT, negative dB, e.g. -20"},
            },
            "required": ["design_id", "rate_gtps", "il_max_db", "fext_max_db", "next_max_db"],
            "additionalProperties": False,
        },
    },
    {
        "name": "optimize_pitch",
        "description": (
            "Find the smallest pitch (width + spacing) that meets the budget, keeping the "
            "design's stackup (t, h, er, tand) and length. Every returned design has been "
            "re-simulated with the field solver; it is registered under a new design_id."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "design_id": {"type": "string",
                              "description": "design whose stackup and length to keep"},
                "rate_gtps": _NUM,
                "il_max_db": _NUM,
                "fext_max_db": _NUM,
                "next_max_db": _NUM,
            },
            "required": ["design_id", "rate_gtps", "il_max_db", "fext_max_db", "next_max_db"],
            "additionalProperties": False,
        },
    },
    {
        "name": "explain_response",
        "description": (
            "Explain a design's response at one frequency: loss split into conductor and "
            "dielectric parts (by re-simulating with each removed), even/odd mode beating "
            "(predicted frequency where the signal transfers to the neighbour), and "
            "impedance mismatch ripple."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"design_id": {"type": "string"}, "f_ghz": _NUM},
            "required": ["design_id", "f_ghz"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sweep_parameter",
        "description": (
            "Vary one parameter of a design (others fixed) and report insertion loss, FEXT, "
            "NEXT and odd-mode impedance at one frequency, for what-if questions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "design_id": {"type": "string"},
                "parameter": {"type": "string", "enum": ["w_um", "s_um", "t_um", "h_um",
                                                         "er", "tand", "length_mm"]},
                "values": {"type": "array", "items": _NUM, "minItems": 1, "maxItems": 12},
                "f_ghz": _NUM,
            },
            "required": ["design_id", "parameter", "values", "f_ghz"],
            "additionalProperties": False,
        },
    },
]
