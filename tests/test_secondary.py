import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cgmr import secondary as sc
from cgmr.metrics import auc
from test_primary_test import write_candidates


def test_holm_by_hand():
    assert np.allclose(sc.holm([0.01, 0.04, 0.03, np.nan])[:3], [0.03, 0.06, 0.06])
    assert np.isnan(sc.holm([0.01, np.nan])[1]) and sc.holm([0.6, 0.7]).max() == 1.0


def test_delong_matches_its_pairwise_definition_and_the_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p1 = np.round(y + rng.normal(0, 1.2, 300), 1)  # ties count 0.5
    p2 = np.round(0.6 * p1 + rng.normal(0, 1, 300), 1)
    out = sc.delong(y, p1, p2)
    pos, neg = y == 1, y == 0

    def psi(p):
        return (p[pos][:, None] > p[neg][None]) + 0.5 * (p[pos][:, None] == p[neg][None])

    c = np.array([1, -1])
    se = np.sqrt(c @ np.cov([psi(p).mean(1) for p in (p1, p2)]) @ c / pos.sum()
                 + c @ np.cov([psi(p).mean(0) for p in (p1, p2)]) @ c / neg.sum())
    assert np.isclose(out['auc'], auc(y, p1)) and np.isclose(out['auc_ref'], auc(y, p2))
    assert np.isclose(out['ci_high'] - out['estimate'], sc.Z * se)
    draws = [np.r_[rng.choice(np.flatnonzero(pos), pos.sum()), rng.choice(np.flatnonzero(neg), neg.sum())]
             for _ in range(1000)]
    boot_sd = np.std([auc(y[i], p1[i]) - auc(y[i], p2[i]) for i in draws])
    assert abs(se / boot_sd - 1) < 0.15
    same = sc.delong(y, p1, p1)
    assert same['estimate'] == 0 and same['p'] == 1.0


def test_calibration_recovers_intercept_and_slope():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1.5, 20000)
    calibrated = sc.calibration(rng.random(z.size) < expit(z), expit(z))
    assert abs(calibrated['intercept']) < 0.05 and abs(calibrated['slope'] - 1) < 0.05
    off = sc.calibration(rng.random(z.size) < expit(0.5 + 0.6 * z), expit(z))
    assert off['slope_ci_low'] < 0.6 < off['slope_ci_high'] and off['intercept'] > 0.3


def test_net_benefit_by_hand():
    y, p = np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.6, 0.1])
    assert sc.net_benefit(y, p, 0.5) == 0.0
    assert np.isclose(sc.net_benefit(y, p, 0.2), (2 - 0.25) / 4)
    assert np.isclose(sc.net_benefit(y, np.ones(4), 0.2), 0.5 - 0.5 * 0.25)


def write_study(root):
    """write_candidates' fake runs for every model, B1's run, and a cohort table with age and race."""
    b1 = write_candidates(root / 'runs')
    for source, name in (('B7', 'B2'), ('B5', 'B6'), ('B3', 'B9')):
        shutil.copytree(root / 'runs' / source, root / 'runs' / name)
    rng = np.random.default_rng(3)
    race = rng.choice(['white', 'black', 'other'], len(b1), p=[0.6, 0.25, 0.15])
    cohort = b1[['pid', 'trial']].assign(age=rng.normal(50, 10, len(b1)).round(),
                                         race_white=(race == 'white') * 1.0, race_black=(race == 'black') * 1.0)
    cohort.loc[:2, 'age'] = np.nan  # sits out of the age rows
    (root / 'tables').mkdir()
    cohort.to_csv(root / 'tables' / 'cohort.csv', index=False)
    cohort[['pid', 'trial']].assign(cv_fold=0).to_csv(root / 'tables' / 'folds.csv', index=False)
    return b1


def test_sealed_run_reads_no_outer_prediction_and_unsealed_writes_every_table(tmp_path, monkeypatch):
    b1 = write_study(tmp_path)
    kept = {}
    for name in sc.MODELS:
        path = tmp_path / 'runs' / name / 'primary' / 'predictions.csv'
        kept[path] = pd.read_csv(path)
        kept[path].drop(columns='p').to_csv(path, index=False)
    monkeypatch.setattr(sys, 'argv', ['secondary', '--output-dir', str(tmp_path)])
    sc.main()
    out = tmp_path / 'secondary'
    variability = pd.read_csv(out / 'variability.csv')
    assert len(variability) == 11 * 6 and not (out / 'models.csv').exists()
    monkeypatch.setattr(sys, 'argv', ['secondary', '--output-dir', str(tmp_path), '--unseal'])
    with pytest.raises(ValueError, match=r"\['p'\]"):  # the tables need them
        sc.main()

    for path, frame in kept.items():
        frame.to_csv(path, index=False)
    monkeypatch.setattr(sc, 'N_BOOT', 50)
    sc.main()
    models = pd.read_csv(out / 'models.csv').set_index('model')
    assert np.isclose(models.loc['final', 'delta'], models.loc['E1', 'delta'])  # E1 is chosen in every split
    assert models.loc[['B1', 'final'], 'p_holm'].isna().all()
    assert (models.loc[sc.MODELS, 'p_holm'] >= models.loc[sc.MODELS, 'p'] - 1e-12).all()
    h3 = pd.read_csv(out / 'h3.csv')
    assert h3.delta.item() == 0 and h3.p.item() == 1 and not h3.supported.item()  # M2 and M4 are the same fake
    final = pd.read_csv(out / 'final_vs_b1.csv').set_index('measure')
    assert final.p_holm.notna().sum() == 3 and final.loc['AUC', 'delta'] > 0
    subgroups = pd.read_csv(out / 'subgroups.csv').set_index('subgroup')
    assert subgroups.loc[['age < 50', 'age >= 50'], 'patients'].sum() == len(b1) - 3
    assert subgroups.loc[['white', 'black', 'other race'], 'patients'].sum() == len(b1)
    assert len(pd.read_csv(out / 'calibration.csv')) == 2 * 3 and len(pd.read_csv(out / 'subtypes.csv')) == 2
    curve = pd.read_csv(out / 'decision_curve.csv')
    rate = b1.pcr.mean()
    assert len(curve) == 51 and np.isclose(curve.treat_all.iloc[0], rate - (1 - rate) * 0.1 / 0.9)
