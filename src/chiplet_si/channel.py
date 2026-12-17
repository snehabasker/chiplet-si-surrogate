"""Coupled die-to-die channel: geometry -> RLGC(f) -> 4-port S-parameters -> SI metrics.

Port map (single-ended, 50 ohm reference): 1 = victim near, 2 = aggressor near,
3 = victim far, 4 = aggressor far. Insertion loss is S31, NEXT is S21, FEXT is S41.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dielectric import djordjevic_sarkar
from .geometry import CoupledMicrostrip
from .mtl import db, internal_impedance, mtl_sparams
from .xsection import coupled_microstrip_xsection, inductance_from_air

DEFAULT_FREQS = np.arange(1, 161) * 0.25e9  # 0.25 .. 40 GHz, uniform (FFT-friendly)


@dataclass
class ChannelResult:
    freqs: np.ndarray  # (F,)
    S: np.ndarray  # (F, 4, 4)
    C: np.ndarray  # (2, 2) F/m at f_ref (real part)
    L: np.ndarray  # (2, 2) H/m external
    z_even: float
    z_odd: float
    eeff_even: float = float("nan")  # effective permittivity of the even / odd mode
    eeff_odd: float = float("nan")

    @property
    def il_db(self) -> np.ndarray:
        """Insertion loss in dB (positive number = loss)."""
        return -db(self.S[:, 2, 0])

    @property
    def next_db(self) -> np.ndarray:
        return db(self.S[:, 1, 0])

    @property
    def fext_db(self) -> np.ndarray:
        return db(self.S[:, 3, 0])

    @property
    def rl_db(self) -> np.ndarray:
        return -db(self.S[:, 0, 0])

    def at(self, f: float) -> dict[str, float]:
        """SI metrics at frequency f (linear interpolation in dB)."""
        out = {}
        for name in ("il_db", "next_db", "fext_db", "rl_db"):
            out[name] = float(np.interp(f, self.freqs, getattr(self, name)))
        return out


def simulate(
    g: CoupledMicrostrip, freqs: np.ndarray = DEFAULT_FREQS, *, z_ref: float = 50.0, **mesh
) -> ChannelResult:
    freqs = np.asarray(freqs, dtype=float)
    xs = coupled_microstrip_xsection(g.w, g.s, g.t, g.h, **mesh)
    c_air = xs.capacitance(1.0)
    c_ref = xs.capacitance(g.er)
    d = 1e-3 * g.er
    dc_deps = (xs.capacitance(g.er + d) - c_ref) / d
    L = inductance_from_air(c_air)

    eps = djordjevic_sarkar(g.er, g.tand, g.f_ref, freqs)  # (F,)
    # First-order expansion of C in the substrate permittivity around er (eps varies by a
    # few percent over the band); keeps one real solve per design instead of one per freq.
    Cf = c_ref[None] + (eps - g.er)[:, None, None] * dc_deps[None]
    w = 2 * np.pi * freqs
    zint = internal_impedance(freqs, g.w, g.t, g.sigma)
    Z = 1j * w[:, None, None] * L[None] + zint[:, None, None] * np.eye(2)[None]
    Y = 1j * w[:, None, None] * Cf
    S = mtl_sparams(freqs, Z, Y, g.length, z_ref=z_ref)

    ce, co = c_ref[0, 0] + c_ref[0, 1], c_ref[0, 0] - c_ref[0, 1]
    ce0, co0 = c_air[0, 0] + c_air[0, 1], c_air[0, 0] - c_air[0, 1]
    le, lo = L[0, 0] + L[0, 1], L[0, 0] - L[0, 1]
    return ChannelResult(
        freqs=freqs, S=S, C=c_ref.real, L=L,
        z_even=float(np.sqrt(le / ce)), z_odd=float(np.sqrt(lo / co)),
        eeff_even=float(ce / ce0), eeff_odd=float(co / co0),
    )
