"""Causal wideband dielectric model (Djordjevic-Sarkar).

A constant (er, tand) over frequency violates Kramers-Kronig, which makes the resulting
S-parameters non-causal. The Djordjevic-Sarkar model spreads a continuum of Debye poles
between 10**m1 and 10**m2 Hz, so eps(f) is analytic in the lower half-plane (e^{j omega t}
convention) and matches the given (er, tand) at f_ref exactly.

    eps(w) = eps_inf + K * log10((w2 + j w) / (w1 + j w)),   K = d_eps / (m2 - m1)
"""

from __future__ import annotations

import numpy as np

M1, M2 = 4.0, 12.0  # 10 kHz .. 1 THz


def _log_term(f: np.ndarray | float) -> np.ndarray:
    w = 2 * np.pi * np.asarray(f, dtype=float)
    w1, w2 = 2 * np.pi * 10**M1, 2 * np.pi * 10**M2
    return np.log10((w2 + 1j * w) / (w1 + 1j * w))


def djordjevic_sarkar(er: float, tand: float, f_ref: float, f: np.ndarray | float) -> np.ndarray:
    """Complex relative permittivity eps' - j eps'' at frequencies ``f``."""
    if tand == 0:
        return np.full(np.shape(f), er, dtype=complex)
    L = _log_term(f_ref)
    K = -er * tand / L.imag  # L.imag < 0, so K > 0
    eps_inf = er - K * L.real
    return eps_inf + K * _log_term(f)
