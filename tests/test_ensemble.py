import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cgmr.ensemble import load, stack
from cgmr.metrics import strata_key, stratified_auc


def write_runs(root, n=900, seed=0):
    """Three fake components in the runners' layout: one informative over B1, one pure noise, one image-only.
    Each also holds a decoy config that was not chosen, which the ensemble must ignore."""
    rng = np.random.default_rng(seed)
    cohort = pd.DataFrame({'pid': [f'P{i:04d}' for i in range(n)], 'key': range(n),
                           'trial': rng.choice(['ispy2', 'duke'], n), 'subtype': rng.choice(['tnbc', 'her2pos'], n)})
    b = rng.normal(size=n) + 0.8 * (cohort.subtype == 'tnbc').to_numpy()  # B1's logit
    signal = rng.normal(size=n)  # what B1 does not see
    cohort['pcr'] = (rng.random(n) < expit(b + 1.5 * signal - 0.5)).astype(int)
    fold = rng.integers(0, 5, n)
    scores = {'B3': b + signal + rng.normal(scale=0.3, size=n),
              'B7': b + rng.normal(size=n),
              'B5': 0.8 * signal + rng.normal(scale=0.5, size=n)}
    for name, score in scores.items():
        inner, tests = [], []
        for f in range(5):
            for r in set(range(5)) - {f}:
                rows = cohort[fold == r]
                jitter = rng.normal(scale=0.05, size=len(rows))
                for config, p in (('C1', expit(score[fold == r] + jitter)), ('C0', rng.random(len(rows)))):
                    inner.append(rows.assign(p=p, p_b1=expit(b[fold == r]), config=config, outer=f, run=r))
            tests.append(cohort[fold == f].assign(p=expit(score[fold == f]), p_b1=expit(b[fold == f]),
                                                  analysis='primary', outer=f, config='C1'))
        run_dir = root / name / 'primary'
        run_dir.mkdir(parents=True)
        pd.concat(inner).to_csv(run_dir / 'inner_predictions.csv', index=False)
        pd.concat(tests).to_csv(run_dir / 'predictions.csv', index=False)
        (run_dir / 'selection.json').write_text(json.dumps({str(f): {'chosen': 'C1'} for f in range(5)}))
    return cohort, b


def test_stacking_weights_the_informative_component_and_stays_paired(tmp_path):
    cohort, b = write_runs(tmp_path)
    loaded = {n: load(tmp_path / n / 'primary') for n in ('B3', 'B7', 'B5')}
    assert all(set(inner.config) == {'C1'} for inner, _ in loaded.values())  # the decoy config is ignored
    predictions, inner, selection = stack({n: i for n, (i, _) in loaded.items()},
                                          {n: t for n, (_, t) in loaded.items()}, 'primary')
    weights = pd.DataFrame([s['weights'] for s in selection.values()])
    assert (weights.B3 > 3 * weights.B7).all() and (weights.B5 > 0).all() and (weights >= 0).all().all()
    strata = strata_key(inner.trial, inner.subtype)
    assert stratified_auc(inner.pcr, inner.p, strata) > stratified_auc(inner.pcr, inner.p_b1, strata) + 0.05
    assert predictions.pid.is_unique and len(predictions) == len(cohort)  # each patient is tested once
    assert np.allclose(predictions.set_index('key').p_b1.sort_index(), expit(b))  # paired with B1


def test_components_must_agree_on_b1(tmp_path):
    write_runs(tmp_path)
    loaded = {n: load(tmp_path / n / 'primary') for n in ('B3', 'B7')}
    inner = {n: i for n, (i, _) in loaded.items()}
    inner['B7'] = inner['B7'].assign(p_b1=expit(np.log(inner['B7'].p_b1 / (1 - inner['B7'].p_b1)) + 0.01))
    with pytest.raises(ValueError, match="disagree on B1"):
        stack(inner, None, 'primary')


def test_a_sensitivity_analysis_restacks_with_a_replaced_component(tmp_path, monkeypatch):
    import shutil
    import sys

    from cgmr import ensemble
    write_runs(tmp_path / 'runs')
    shutil.copytree(tmp_path / 'runs' / 'B7', tmp_path / 'runs' / 'B7-X')
    base = ['ensemble', '--output-dir', str(tmp_path), '--components', 'B3', 'B5', 'B7']
    for extra in ([], ['--replace', 'B7=B7-X', '--name', 'E1-X']):
        monkeypatch.setattr(sys, 'argv', base + extra)
        ensemble.main()
    main, swapped = (pd.read_csv(tmp_path / 'runs' / n / 'primary' / 'inner_predictions.csv') for n in ('E1', 'E1-X'))
    assert np.allclose(main.p, swapped.p)  # the same component, read from another folder
    assert json.loads((tmp_path / 'runs' / 'E1-X' / 'primary' / 'config.json').read_text())['replaced'] == {'B7': 'B7-X'}
    monkeypatch.setattr(sys, 'argv', base + ['--replace', 'B7=B7-X'])
    with pytest.raises(SystemExit):  # a replaced E1 must not overwrite the main one
        ensemble.main()
