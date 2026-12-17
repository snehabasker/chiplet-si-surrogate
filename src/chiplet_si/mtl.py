"""Multiconductor transmission line (MTL) -> 2N-port S-parameters.

Telegrapher's equations for N coupled lines:  dV/dz = -Z I,  dI/dz = -Y V, with
per-unit-length Z = R + j omega L and Y = G + j omega C (N x N, frequency dependent).
The chain matrix over length l is expm(-[[0, Z], [Y, 0]] l), which is exact for a uniform
line. Port order: near ends 1..N, then far ends N+1..2N (line k: port k -> port N+k).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .xsection import MU0


def internal_impedance(f: np.ndarray, w: float, t: float, sigma: float) -> np.ndarray:
    """Causal conductor internal impedance per unit length (ohm/m).

    Z_int = R_dc * sqrt(1 + j omega/omega0): R_dc at low frequency, (1 + j) R_s / w at high
    frequency (skin effect on the current-carrying face, ground return lumped in). The
    branch point sits in the upper half-plane, so Z_int is causal.
    """
    rdc = 1.0 / (sigma * w * t)
    omega0 = rdc**2 * sigma * w**2 / MU0
    return rdc * np.sqrt(1 + 1j * 2 * np.pi * np.asarray(f) / omega0)


def mtl_sparams(
    f: np.ndarray, Z: np.ndarray, Y: np.ndarray, length: float, z_ref: float = 50.0
) -> np.ndarray:
    """S-parameters (F, 2N, 2N) of a uniform MTL; Z, Y have shape (F, N, N)."""
    f = np.asarray(f, dtype=float)
    if np.any(f <= 0):
        raise ValueError("frequencies must be > 0")
    nf, n, _ = Z.shape
    M = np.zeros((nf, 2 * n, 2 * n), dtype=complex)
    M[:, :n, n:] = Z
    M[:, n:, :n] = Y
    Phi = expm(-M * length)
    A, B = Phi[:, :n, :n], Phi[:, :n, n:]
    Cm, D = Phi[:, n:, :n], Phi[:, n:, n:]
    Ci = np.linalg.inv(Cm)
    # V0 = -Ci D I0 - Ci Ifar ;  Vl = (B - A Ci D) I0 - A Ci Ifar   (Ifar flows into far port)
    Zp = np.empty((nf, 2 * n, 2 * n), dtype=complex)
    Zp[:, :n, :n] = -Ci @ D
    Zp[:, :n, n:] = -Ci
    Zp[:, n:, :n] = B - A @ Ci @ D
    Zp[:, n:, n:] = -A @ Ci
    eye = np.eye(2 * n)
    # S = (Z - z_ref)(Z + z_ref)^-1, solved via the transpose: (Z + z_ref)^T S^T = (Z - z_ref)^T
    T = (0, 2, 1)
    St = np.linalg.solve((Zp + z_ref * eye).transpose(T), (Zp - z_ref * eye).transpose(T))
    return St.transpose(T)


def db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))
