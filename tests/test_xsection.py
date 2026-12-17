import numpy as np
import pytest

from chiplet_si.xsection import (
    C0,
    CrossSection,
    Rect,
    coupled_microstrip_xsection,
    graded_points,
    inductance_from_air,
    single_microstrip_xsection,
)


def hammerstad_jensen(u: float, er: float, tn: float) -> float:
    """Microstrip Z0 (Hammerstad & Jensen 1980, with their thickness correction)."""
    du1 = tn / np.pi * np.log(1 + 4 * np.e / (tn / np.tanh(np.sqrt(6.517 * u)) ** 2))
    dur = 0.5 * (1 + 1 / np.cosh(np.sqrt(er - 1))) * du1

    def z01(u):
        f = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
        return 376.73 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + (2 / u) ** 2))

    def eeff(u):
        a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49
        a += np.log(1 + (u / 18.1) ** 3) / 18.7
        b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
        return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)

    ur = u + dur
    return z01(ur) / np.sqrt(eeff(ur))


@pytest.mark.parametrize("u", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("er", [3.5, 9.8])
def test_single_microstrip_matches_closed_form(u, er):
    h = 10e-6
    xs = single_microstrip_xsection(u * h, h / 20, h)
    c, ca = xs.capacitance(er)[0, 0], xs.capacitance(1.0)[0, 0]
    z = 1 / (C0 * np.sqrt(c * ca))
    assert z == pytest.approx(hammerstad_jensen(u, er, 1 / 20), rel=0.015)


def test_effective_permittivity_between_one_and_er():
    xs = single_microstrip_xsection(10e-6, 1e-6, 10e-6)
    eeff = xs.capacitance(4.0)[0, 0] / xs.capacitance(1.0)[0, 0]
    assert (1 + 4.0) / 2 < eeff < 4.0


def test_coupled_capacitance_matrix_is_physical():
    xs = coupled_microstrip_xsection(2e-6, 2e-6, 1e-6, 2e-6)
    C = xs.capacitance(3.5)
    assert C[0, 1] == pytest.approx(C[1, 0], rel=1e-6)
    assert C[0, 0] == pytest.approx(C[1, 1], rel=1e-6)  # symmetric geometry
    assert C[0, 1] < 0 < C[0, 0]  # Maxwell matrix: negative mutual term
    assert np.all(np.linalg.eigvalsh(C) > 0)
    L = inductance_from_air(xs.capacitance(1.0))
    assert L[0, 1] > 0 and np.all(np.linalg.eigvalsh(L) > 0)


def test_coupling_decreases_with_spacing():
    ratios = []
    for s in (1e-6, 3e-6, 10e-6):
        C = coupled_microstrip_xsection(2e-6, s, 1e-6, 2e-6).capacitance(3.5)
        ratios.append(-C[0, 1] / C[0, 0])
    assert ratios[0] > ratios[1] > ratios[2] > 0


def test_complex_permittivity_gives_loss_conductance():
    xs = single_microstrip_xsection(5e-6, 1e-6, 5e-6)
    C = xs.capacitance(3.5 - 0.035j)
    assert C[0, 0].imag < 0  # C' - j C'': G = omega C'' > 0
    assert -C[0, 0].imag / C[0, 0].real < 0.01  # filling factor < 1


def test_graded_points_cover_interval_monotonically():
    p = graded_points(0.0, 1.0, 0.001, 1.3, 0.1)
    assert p[0] == 0.0 and p[-1] == 1.0
    d = np.diff(p)
    assert np.all(d > 0) and d.max() <= 0.1 + 1e-12 and d[0] <= 0.001 + 1e-12


def test_invalid_geometry_rejected():
    with pytest.raises(ValueError):
        Rect(1.0, 0.5, 0.0, 1.0)
    with pytest.raises(ValueError):
        CrossSection([Rect(0, 1e-6, 0.5e-6, 1e-6)], substrate_h=1e-6)  # buried below surface
    with pytest.raises(ValueError):
        CrossSection([], substrate_h=1e-6)
