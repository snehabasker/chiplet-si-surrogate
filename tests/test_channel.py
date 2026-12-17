from dataclasses import replace

import numpy as np
import pytest

from chiplet_si.channel import simulate
from chiplet_si.geometry import MM, UM, CoupledMicrostrip

BASE = CoupledMicrostrip(w=15 * UM, s=20 * UM, t=12 * UM, h=25 * UM, er=3.4, tand=0.01,
                         length=10 * MM)
F = np.array([0.25e9, 4e9, 16e9, 32e9])


def test_channel_is_reciprocal_and_passive():
    r = simulate(BASE, F)
    np.testing.assert_allclose(r.S, r.S.transpose(0, 2, 1), atol=1e-12)
    assert np.linalg.svd(r.S, compute_uv=False).max() < 1.0


def test_loss_grows_with_frequency_and_length_when_matched():
    # Against a matched reference there is no mismatch ripple, so loss is monotone.
    z_ref = np.sqrt(simulate(BASE, F[:1]).z_even * simulate(BASE, F[:1]).z_odd)
    short = simulate(BASE, F, z_ref=z_ref)
    long = simulate(replace(BASE, length=20 * MM), F, z_ref=z_ref)
    assert np.all(np.diff(short.il_db) > 0)
    assert np.all(long.il_db > short.il_db)


def test_mismatched_loss_can_ripple_with_length():
    # Regression guard for the metric definition: at 50 ohm the 20 mm line can show *less*
    # |S31| loss than the 10 mm one at some frequency (standing waves). Metrics must not
    # assume monotonicity in length.
    f = np.linspace(0.25e9, 8e9, 64)
    short = simulate(BASE, f)
    long = simulate(replace(BASE, length=20 * MM), f)
    assert np.any(long.il_db < short.il_db)


def test_wider_spacing_reduces_crosstalk():
    near = simulate(replace(BASE, s=10 * UM), F)
    far = simulate(replace(BASE, s=40 * UM), F)
    assert np.all(far.fext_db < near.fext_db)
    assert np.all(far.next_db < near.next_db)
    assert far.z_even / far.z_odd < near.z_even / near.z_odd


def test_low_frequency_loss_is_resistive_divider():
    g = CoupledMicrostrip(w=2 * UM, s=4 * UM, t=1 * UM, h=2 * UM, er=3.5, tand=0.002,
                          length=2 * MM)
    r = simulate(g, np.array([1e6]))
    rdc = g.length / (g.sigma * g.w * g.t)
    assert r.il_db[0] == pytest.approx(20 * np.log10((100 + rdc) / 100), abs=0.05)


def test_invalid_design_rejected():
    with pytest.raises(ValueError):
        replace(BASE, w=-1.0)
    with pytest.raises(ValueError):
        replace(BASE, er=0.5)
