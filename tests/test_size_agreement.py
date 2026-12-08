"""Agreement metrics of reports/size_agreement.py on inputs with known answers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'reports'))
import size_agreement as sa  # noqa: E402
from cgmr.robustness import icc31  # noqa: E402


def test_identical_volumes_agree_perfectly():
    v = np.random.default_rng(0).lognormal(2, 1, 300)
    m = sa.point_metrics(v, v, 'log')
    assert m['icc_a1'] == pytest.approx(1) and m['ccc'] == pytest.approx(1)
    assert m['abs_err_pct_median'] == 0 and m['within_5pct'] == 1
    assert m['ba_bias_pct'] == pytest.approx(0) and m['ba_loa_low_pct'] == pytest.approx(0)


def test_constant_ratio_is_bias_with_zero_width_limits():
    v = np.random.default_rng(1).lognormal(2, 1, 300)
    m = sa.point_metrics(v, 1.1 * v, 'log')
    assert m['ba_bias_pct'] == pytest.approx(10) and m['abs_err_pct_median'] == pytest.approx(10)
    assert m['ba_loa_low_pct'] == pytest.approx(10) and m['ba_loa_high_pct'] == pytest.approx(10)
    assert m['ccc'] < 1 and m['spearman'] == pytest.approx(1)  # perfect ranking, imperfect agreement


def test_icc_a1_matches_consistency_icc_without_bias_and_drops_with_it():
    rng = np.random.default_rng(2)
    x = rng.normal(size=400)
    y = x + rng.normal(scale=0.5, size=400)
    assert sa.icc_a1(x, y) == pytest.approx(icc31(x, y), abs=0.01)
    assert sa.icc_a1(x, y + 1.0) < icc31(x, y + 1.0) - 0.1  # absolute agreement penalises a shift; consistency does not


def test_diameters_in_mm():
    d = np.array([10.0, 20.0, 30.0, 40.0])
    m = sa.point_metrics(d, d + 2, 'mm')
    assert m['ba_bias_mm'] == pytest.approx(2) and m['abs_err_mm_median'] == pytest.approx(2)


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(3)
    ref = rng.lognormal(2, 1, 200)
    test = ref * rng.lognormal(0, 0.05, 200)
    m = sa.agreement(ref, test, 'log', np.random.default_rng(4))
    assert m['icc_a1_lo'] <= m['icc_a1'] <= m['icc_a1_hi']
    assert m['ba_bias_pct_lo'] <= m['ba_bias_pct'] <= m['ba_bias_pct_hi']


def test_synthetic_sphere_mesh_matches_true_size(monkeypatch):
    monkeypatch.setattr(sa, 'SHAPES', [('sphere r20', (20, 20, 20))])
    out = sa.synthetic({'ispy2': (2.0, 0.7, 0.7)}, np.random.default_rng(5), repeats=1)
    assert len(out) == 2  # the unclosed and the closed pipeline
    assert (out.mesh_err_pct.abs() < 1).all() and (out.diam_err_mm.abs() < 2.5).all()
