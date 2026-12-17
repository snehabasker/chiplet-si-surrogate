import numpy as np
import pytest

from chiplet_si.dielectric import djordjevic_sarkar
from chiplet_si.mtl import internal_impedance, mtl_sparams
from chiplet_si.xsection import C0, MU0

F = np.linspace(0.1e9, 40e9, 50)


def single_line(z0: float, eeff: float, r: float = 0.0, g: float = 0.0):
    L = z0 * np.sqrt(eeff) / C0
    C = np.sqrt(eeff) / (C0 * z0)
    w = 2 * np.pi * F
    Z = (r + 1j * w * L)[:, None, None]
    Y = (g + 1j * w * C)[:, None, None]
    return Z, Y


def analytic_two_port(Z, Y, length, z_ref=50.0):
    z, y = Z[:, 0, 0], Y[:, 0, 0]
    zc, gam = np.sqrt(z / y), np.sqrt(z * y)
    a = d = np.cosh(gam * length)
    b = zc * np.sinh(gam * length)
    c = np.sinh(gam * length) / zc
    den = a + b / z_ref + c * z_ref + d
    s11 = (a + b / z_ref - c * z_ref - d) / den
    s21 = 2 / den
    return s11, s21


@pytest.mark.parametrize("r,g", [(0.0, 0.0), (500.0, 1e-3)])
def test_single_line_matches_abcd_formula(r, g):
    Z, Y = single_line(42.0, 2.8, r, g)
    S = mtl_sparams(F, Z, Y, 3e-3)
    s11, s21 = analytic_two_port(Z, Y, 3e-3)
    np.testing.assert_allclose(S[:, 0, 0], s11, atol=1e-9)
    np.testing.assert_allclose(S[:, 1, 0], s21, atol=1e-9)


def test_matched_lossless_line_is_pure_delay():
    Z, Y = single_line(50.0, 3.0)
    S = mtl_sparams(F, Z, Y, 5e-3)
    np.testing.assert_allclose(np.abs(S[:, 1, 0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(np.abs(S[:, 0, 0]), 0.0, atol=1e-9)
    delay = -np.unwrap(np.angle(S[:, 1, 0])) / (2 * np.pi * F)
    np.testing.assert_allclose(delay, 5e-3 * np.sqrt(3.0) / C0, rtol=1e-6)


def coupled_lossless():
    L = np.array([[4e-7, 1e-7], [1e-7, 4e-7]])
    C = np.array([[1.2e-10, -0.3e-10], [-0.3e-10, 1.2e-10]])
    w = 2 * np.pi * F
    return 1j * w[:, None, None] * L, 1j * w[:, None, None] * C


def test_lossless_coupled_lines_conserve_energy_and_are_reciprocal():
    Z, Y = coupled_lossless()
    S = mtl_sparams(F, Z, Y, 4e-3)
    np.testing.assert_allclose(S, S.transpose(0, 2, 1), atol=1e-10)
    unitary = np.conj(S.transpose(0, 2, 1)) @ S
    np.testing.assert_allclose(unitary, np.broadcast_to(np.eye(4), unitary.shape), atol=1e-9)


def test_lossy_coupled_lines_are_passive():
    Z, Y = coupled_lossless()
    Z = Z + 2000.0 * np.eye(2)
    S = mtl_sparams(F, Z, Y, 4e-3)
    assert np.linalg.svd(S, compute_uv=False).max() < 1.0


def test_nonpositive_frequency_rejected():
    Z, Y = single_line(50.0, 3.0)
    with pytest.raises(ValueError):
        mtl_sparams(np.r_[0.0, F[1:]], Z, Y, 1e-3)


def test_internal_impedance_limits():
    w, t, sigma = 10e-6, 5e-6, 5.8e7
    zlo = internal_impedance(np.array([1.0]), w, t, sigma)[0]
    assert zlo.real == pytest.approx(1 / (sigma * w * t), rel=1e-6)
    f = 1e12  # deep skin effect
    zhi = internal_impedance(np.array([f]), w, t, sigma)[0]
    rs = np.sqrt(np.pi * f * MU0 / sigma)
    assert zhi.real == pytest.approx(rs / w, rel=0.01)
    assert zhi.imag == pytest.approx(zhi.real, rel=0.01)


def test_djordjevic_sarkar_matches_reference_and_disperses():
    f = np.array([1e9, 10e9, 40e9])
    eps = djordjevic_sarkar(3.5, 0.01, 10e9, f)
    assert eps[1].real == pytest.approx(3.5, rel=1e-12)
    assert -eps[1].imag / eps[1].real == pytest.approx(0.01, rel=1e-12)
    assert eps[0].real > eps[1].real > eps[2].real  # normal dispersion
    assert np.all(eps.imag < 0)
    np.testing.assert_allclose(djordjevic_sarkar(3.5, 0.0, 10e9, f), 3.5)
