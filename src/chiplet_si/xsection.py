"""2D quasi-static field solver for multiconductor transmission-line cross-sections.

Solves Laplace's equation  div(eps grad phi) = 0  with a finite-volume scheme on a graded
rectilinear grid. Signal conductors are rectangles held at fixed potentials; the ground
plane is the bottom boundary (y = 0) and the far box walls are grounded too (they sit many
feature sizes away, see ``box_factor``). The per-unit-length capacitance matrix follows
from the charge on each conductor, which is the finite-volume residual summed over its
nodes. Permittivity may be complex (eps' - j eps''), giving the conductance matrix
G = omega * (-Im C) as well.

Units: metres, farads per metre.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)


@dataclass(frozen=True)
class Rect:
    x0: float
    x1: float
    y0: float
    y1: float

    def __post_init__(self) -> None:
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise ValueError(f"degenerate conductor {self}")


def graded_points(a: float, b: float, h0: float, ratio: float, hmax: float) -> np.ndarray:
    """Points from a to b, fine (h0) at both ends and growing geometrically to the middle."""
    length = b - a
    if length <= 0:
        raise ValueError("b must be > a")
    if length <= 2 * h0:
        n = max(1, int(np.ceil(length / h0)))
        return np.linspace(a, b, n + 1)
    steps: list[float] = []
    h, total = h0, 0.0
    while total < length / 2:
        steps.append(h)
        total += h
        h = min(h * ratio, hmax)
    half = np.cumsum(steps) * (length / 2 / total)  # shrink so the halves meet exactly
    left = a + half[:-1]
    right = b - half[:-1]
    return np.concatenate([[a], left, [(a + b) / 2], right[::-1], [b]])


def _mesh(keys: Sequence[float], h0: float, ratio: float, hmax: float) -> np.ndarray:
    keys = np.unique(np.asarray(keys, dtype=float))
    pairs = zip(keys[:-1], keys[1:], strict=True)
    parts = [graded_points(lo, hi, h0, ratio, hmax)[:-1] for lo, hi in pairs]
    return np.concatenate([*parts, keys[-1:]])


class CrossSection:
    """A meshed cross-section: conductors on top of one dielectric layer over ground.

    The mesh is built once; :meth:`capacitance` can then be evaluated for any (complex)
    substrate permittivity, which is how the dielectric dispersion is handled cheaply.
    """

    def __init__(
        self,
        conductors: Sequence[Rect],
        substrate_h: float,
        *,
        cells_per_feature: int = 6,
        ratio: float = 1.3,
        box_factor: float = 12.0,
    ) -> None:
        if not conductors:
            raise ValueError("need at least one conductor")
        if substrate_h <= 0:
            raise ValueError("substrate_h must be > 0")
        for c in conductors:
            if c.y0 < substrate_h - 1e-15:
                raise ValueError("conductors must sit on or above the substrate")
        self.conductors = list(conductors)
        self.substrate_h = substrate_h

        xs_c = sorted({v for c in conductors for v in (c.x0, c.x1)})
        ys_c = sorted({v for c in conductors for v in (c.y0, c.y1)})
        features = [c.x1 - c.x0 for c in conductors] + [c.y1 - c.y0 for c in conductors]
        features += [b - a for a, b in zip(xs_c[:-1], xs_c[1:], strict=True) if b - a > 0]
        features.append(substrate_h)
        h0 = min(features) / cells_per_feature

        span = max(xs_c[-1] - xs_c[0], substrate_h, ys_c[-1])
        margin = box_factor * span
        self.xs = _mesh([xs_c[0] - margin, *xs_c, xs_c[-1] + margin], h0, ratio, margin / 8)
        self.ys = _mesh([0.0, substrate_h, *ys_c, ys_c[-1] + margin], h0, ratio, margin / 8)

        nx, ny = len(self.xs), len(self.ys)
        self.shape = (ny, nx)
        X, Y = np.meshgrid(self.xs, self.ys)  # (ny, nx)
        tol = 1e-9 * h0
        self.cond_masks = [
            (X >= c.x0 - tol) & (X <= c.x1 + tol) & (Y >= c.y0 - tol) & (Y <= c.y1 + tol)
            for c in conductors
        ]
        boundary = np.zeros(self.shape, dtype=bool)
        boundary[0, :] = boundary[-1, :] = boundary[:, 0] = boundary[:, -1] = True
        fixed = boundary.copy()
        for m in self.cond_masks:
            if (m & boundary).any():
                raise ValueError("conductor touches the box boundary")
            fixed |= m
        self.fixed = fixed.ravel()
        self.free = ~self.fixed
        yc = 0.5 * (self.ys[:-1] + self.ys[1:])
        self.in_substrate = np.broadcast_to((yc < substrate_h)[:, None], (ny - 1, nx - 1))

    @property
    def n_nodes(self) -> int:
        return self.shape[0] * self.shape[1]

    def _stiffness(self, eps_cells: np.ndarray) -> sp.csr_matrix:
        ny, nx = self.shape
        dx, dy = np.diff(self.xs), np.diff(self.ys)
        dtype = np.result_type(eps_cells, float)
        # x-directed edges (ny, nx-1): cells below/above, each with half its height
        ep = np.zeros((ny + 1, nx - 1), dtype=dtype)
        ep[1:-1] = eps_cells
        dyp = np.zeros(ny + 1)
        dyp[1:-1] = dy
        gx = (ep[:-1] * dyp[:-1, None] + ep[1:] * dyp[1:, None]) / (2 * dx[None, :])
        # y-directed edges (ny-1, nx): cells left/right, each with half its width
        eq = np.zeros((ny - 1, nx + 1), dtype=dtype)
        eq[:, 1:-1] = eps_cells
        dxp = np.zeros(nx + 1)
        dxp[1:-1] = dx
        gy = (eq[:, :-1] * dxp[None, :-1] + eq[:, 1:] * dxp[None, 1:]) / (2 * dy[:, None])

        idx = np.arange(self.n_nodes).reshape(ny, nx)
        a = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
        b = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
        g = np.concatenate([gx.ravel(), gy.ravel()])
        diag = np.bincount(a, weights=g.real, minlength=self.n_nodes) + np.bincount(
            b, weights=g.real, minlength=self.n_nodes
        )
        if np.iscomplexobj(g):
            diag = diag + 1j * (
                np.bincount(a, weights=g.imag, minlength=self.n_nodes)
                + np.bincount(b, weights=g.imag, minlength=self.n_nodes)
            )
        rows = np.concatenate([a, b, np.arange(self.n_nodes)])
        cols = np.concatenate([b, a, np.arange(self.n_nodes)])
        vals = np.concatenate([-g, -g, diag])
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.n_nodes, self.n_nodes))

    def capacitance(self, eps_sub: complex = 1.0) -> np.ndarray:
        """Per-unit-length Maxwell capacitance matrix (N x N, F/m).

        Complex ``eps_sub = eps' - j eps''`` gives a complex matrix C' - j C''.
        """
        eps_cells = np.where(self.in_substrate, eps_sub, 1.0)
        if np.isrealobj(eps_cells):
            eps_cells = eps_cells.astype(float)
        K = self._stiffness(eps_cells)
        free, fixed = self.free, self.fixed
        Kff = K[free][:, free].tocsc()
        Kfd = K[free][:, fixed]
        n = len(self.conductors)
        phi_d = np.zeros((int(fixed.sum()), n))
        fixed_idx = np.flatnonzero(fixed)
        pos = {node: k for k, node in enumerate(fixed_idx)}
        for k, m in enumerate(self.cond_masks):
            phi_d[[pos[i] for i in np.flatnonzero(m.ravel())], k] = 1.0
        rhs = -(Kfd @ phi_d)
        phi_f = splu(Kff).solve(np.asarray(rhs, dtype=Kff.dtype))
        phi = np.zeros((self.n_nodes, n), dtype=phi_f.dtype)
        phi[free] = phi_f
        phi[fixed] = phi_d
        residual = K @ phi  # = node charge / eps0
        C = np.array([residual[m.ravel()].sum(axis=0) for m in self.cond_masks]) * EPS0
        return C


def coupled_microstrip_xsection(w: float, s: float, t: float, h: float, **kw) -> CrossSection:
    left = Rect(-s / 2 - w, -s / 2, h, h + t)
    right = Rect(s / 2, s / 2 + w, h, h + t)
    return CrossSection([left, right], h, **kw)


def single_microstrip_xsection(w: float, t: float, h: float, **kw) -> CrossSection:
    return CrossSection([Rect(-w / 2, w / 2, h, h + t)], h, **kw)


def inductance_from_air(C_air: np.ndarray) -> np.ndarray:
    """External inductance matrix L = mu0 eps0 C_air^-1 (exact for TEM/quasi-TEM)."""
    return np.linalg.inv(C_air) / C0**2
