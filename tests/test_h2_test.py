import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cgmr import b1_clinical, build_bundle, h2_test
from cgmr.ablations import c_strat
from cgmr.data import CHEMO, EXTERNAL, TRIAL_ORDER, assign_folds, load_tables, split_plan
from cgmr.ensemble import load, stack
from cgmr.mamamia import external_table
from cgmr.primary_test import CANDIDATES, IDS, check, choose, final_predictions


def write_h2_runs(root, analysis, n=900, n_external=40, seed=0):
    """Fake LOTO or external runs in the runners' layout, on split_plan's own splits: E1 informative over B1,
    Methods 2 and 4 noise, Both image only; B1's run holds their paired p_b1. External patients (NACT-Pilot) carry no
    label in the runs; theirs go to a fake MAMA-MIA clinical table, with one patient left unlabelled."""
    rng = np.random.default_rng(seed)
    m = n_external if analysis == 'external' else 0
    cohort = pd.DataFrame({'pid': [f'P{i:04d}' for i in range(n)] + [f'NACT_{i:02d}' for i in range(1, m + 1)],
                           'key': np.r_[np.arange(n), 10000 + np.arange(1, m + 1)],
                           'trial': np.r_[rng.choice(TRIAL_ORDER, n, p=[0.6, 0.25, 0.15]), ['nact'] * m],
                           'subtype': rng.choice(['tnbc', 'her2pos', 'hrpos_her2neg'], n + m)})
    b, signal = rng.normal(size=n + m), rng.normal(size=n + m)  # B1's logit, and what B1 does not see
    pcr = (rng.random(n + m) < expit(b + 1.5 * signal - 0.5)).astype(int)
    folds = assign_folds(cohort.iloc[:n].assign(pcr=pcr[:n]))
    folds = pd.concat([folds, cohort.iloc[n:][['pid', 'key', 'trial']].assign(cv_fold=-1)], ignore_index=True)
    cohort['pcr'] = np.r_[pcr[:n], np.full(m, np.nan)] if m else pcr
    plan = list(split_plan(folds, analysis))
    outers = list(dict.fromkeys(o for o, *_ in plan))
    scores = {'E1': b + signal, 'M2': b + rng.normal(size=n + m), 'M4': b + rng.normal(size=n + m),
              'Both': 0.5 * signal + rng.normal(size=n + m)}
    for name, score in scores.items():
        inner = [cohort[va].assign(p=expit(score[va] + rng.normal(scale=0.05, size=va.sum())), p_b1=expit(b[va]),
                                   config='C1', outer=o, run=r) for o, r, _, va, _ in plan]
        tests = [cohort[te].assign(p=expit(score[te]), p_b1=expit(b[te]), analysis=analysis, outer=o, config='C1')
                 for o, r, _, _, te in plan if r == 0]
        run = root / name / analysis
        run.mkdir(parents=True)
        pd.concat(inner).to_csv(run / 'inner_predictions.csv', index=False)
        pd.concat(tests).sort_values('pid').to_csv(run / 'predictions.csv', index=False)
        (run / 'selection.json').write_text(json.dumps({str(o): {'chosen': 'C1'} for o in outers}))
    b1 = pd.concat([cohort[te].assign(p=expit(b[te]), analysis=analysis, outer=o) for o, r, _, _, te in plan if r == 0])
    (root / 'B1' / analysis).mkdir(parents=True)
    b1.sort_values('pid').to_csv(root / 'B1' / analysis / 'predictions.csv', index=False)
    labels = pd.DataFrame({'patient_id': cohort.pid[n:], 'pcr': pcr[n:].astype(float)})
    labels.loc[labels.index[:1], 'pcr'] = np.nan
    return b1, labels


def test_loto_tests_each_held_out_trial_from_its_own_choice(tmp_path):
    b1, _ = write_h2_runs(tmp_path, 'loto')
    selection = choose(tmp_path, 'loto')
    assert sorted(selection) == sorted(TRIAL_ORDER) and all(s['chosen'] == 'E1' for s in selection.values())
    final = final_predictions(tmp_path, selection, IDS + ['p_b1', 'p'], 'loto')
    check(final, b1)
    table, result = h2_test.loto_test(final, b1, n_boot=200)
    assert table.trial.tolist() == TRIAL_ORDER and (table.patients == final.trial.value_counts()[TRIAL_ORDER].values).all()
    for row in table.itertuples():
        part = final[final.trial == row.trial]
        ref = part.assign(p=b1.set_index('pid').loc[part.pid, 'p'].to_numpy())
        assert np.isclose(row.delta, c_strat(part, 'p') - c_strat(ref, 'p')) and row.ci_low < row.delta < row.ci_high
    assert (table.p_holm >= table.p - 1e-12).all() and result['trials_above_0'] == 3 and result['consistent']
    assert 'p' not in result['pooled']['delta_c_strat']  # a summary of the three, untested
    assert np.isclose(result['pooled']['delta_c_strat']['estimate'], c_strat(final, 'p') - c_strat(b1, 'p'))
    worse = final.assign(p=np.where(final.trial == 'ispy2', final.p_b1, final.p))
    worse.loc[worse.trial == 'duke', 'p'] = 1 - worse.p_b1  # below B1 in two trials
    assert not h2_test.loto_test(worse, b1, n_boot=50)[1]['consistent']


@pytest.mark.parametrize('analysis', ['loto', 'external'])
def test_sealed_runs_read_no_held_out_prediction_and_no_external_label(tmp_path, monkeypatch, analysis):
    b1, labels = write_h2_runs(tmp_path / 'runs', analysis)
    clinical = tmp_path / 'clinical.xlsx'
    kept = {}
    for name in CANDIDATES:
        path = tmp_path / 'runs' / name / analysis / 'predictions.csv'
        kept[path] = pd.read_csv(path)
        kept[path].drop(columns='p').to_csv(path, index=False)
    base = ['h2_test', '--output-dir', str(tmp_path), '--analysis', analysis, '--clinical', str(clinical)]
    monkeypatch.setattr(sys, 'argv', base)
    h2_test.main()  # the clinical table does not exist yet: the sealed run never opens it
    out = tmp_path / 'h2' / analysis
    assert (out / 'final_pipeline.json').exists() and not (out / 'h2_test.json').exists()
    monkeypatch.setattr(sys, 'argv', base + ['--unseal'])
    with pytest.raises(ValueError, match=r"\['p'\]"):  # the test itself needs them
        h2_test.main()

    for path, frame in kept.items():
        frame.to_csv(path, index=False)
    labels.to_excel(clinical, sheet_name='dataset_info', index=False)
    monkeypatch.setattr(h2_test, 'N_BOOT', 50)
    h2_test.main()
    result = json.loads((out / 'h2_test.json').read_text())
    if analysis == 'loto':
        assert len(pd.read_csv(out / 'loto.csv')) == 3
        return
    final = pd.read_csv(out / 'predictions.csv')
    assert result['unlabelled'] == 1 and len(final) == len(labels) - 1 and 'p' not in result['delta_c_strat']
    assert final.pcr.tolist() == labels.set_index('patient_id').pcr.loc[final.pid].astype(int).tolist()
    ref = final.assign(p=b1.set_index('pid').loc[final.pid, 'p'].to_numpy())
    assert np.isclose(result['delta_c_strat']['estimate'], c_strat(final, 'p') - c_strat(ref, 'p'))


def write_tables(root, cohort, folds, external):
    (root / 'tables').mkdir(parents=True)
    cohort.to_csv(root / 'tables' / 'cohort.csv', index=False)
    folds.to_csv(root / 'tables' / 'folds.csv', index=False)
    external.to_csv(root / 'tables' / EXTERNAL, index=False)


def nact_inputs(n=12, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({'pid': [f'NACT_{i:02d}' for i in range(1, n + 1)], 'key': 10000 + np.arange(1, n + 1),
                         'trial': 'nact', 'subtype': rng.choice(['tnbc', 'unknown'], n), 'age': rng.normal(48, 9, n),
                         'race_white': 1.0, 'race_black': 0.0, 'hr': np.nan, 'her2': 0.0,
                         **{c: float(c == 'chemo_anthra_taxane') for c in CHEMO}, 'mama_mia_id': 'x'})


def test_external_patients_are_only_ever_the_external_analysis_test(tmp_path, cohort_and_folds):
    cohort, folds = cohort_and_folds
    write_tables(tmp_path, cohort, folds, nact_inputs())
    study = load_tables(tmp_path)[0]
    full, full_folds = load_tables(tmp_path, external=True)
    nact = (full.trial == 'nact').to_numpy()
    assert len(study) == len(cohort) and nact.sum() == 12 and full.pcr[nact].isna().all()
    assert (full_folds.cv_fold[nact] == -1).all()
    plan = list(split_plan(full_folds, 'external'))
    assert len(plan) == 5 and all((te == nact).all() and not (tr | va)[nact].any() for _, _, tr, va, te in plan)
    with pytest.raises(ValueError, match='external analysis only'):
        list(split_plan(full_folds, 'primary'))
    nact_inputs().assign(pcr=0).to_csv(tmp_path / 'tables' / EXTERNAL, index=False)
    with pytest.raises(ValueError, match='labels'):
        load_tables(tmp_path, external=True)


def test_b1_predicts_nact_pilot_without_summarising_it(tmp_path, monkeypatch, cohort_and_folds):
    cohort, folds = cohort_and_folds
    write_tables(tmp_path, cohort, folds, nact_inputs())
    monkeypatch.setattr(sys, 'argv', ['b1_clinical', '--output-dir', str(tmp_path), '--analyses', 'external'])
    b1_clinical.main()
    run = tmp_path / 'runs' / 'B1' / 'external'
    predictions = pd.read_csv(run / 'predictions.csv')
    assert predictions.pid.tolist() == nact_inputs().pid.tolist() and predictions.pcr.isna().all()
    assert predictions.p.between(0, 1).all() and (predictions.outer == 'all').all()
    assert list(json.loads((run / 'metrics.json').read_text())) == ['selected']  # nothing scored


def test_e1_stacks_the_external_analysis_for_nact_pilot(tmp_path):
    write_h2_runs(tmp_path, 'external')
    loaded = {as_name: load(tmp_path / name / 'external') for name, as_name in (('E1', 'B3'), ('M2', 'B7'))}
    predictions, inner, selection = stack({n: i for n, (i, _) in loaded.items()},
                                          {n: t for n, (_, t) in loaded.items()}, 'external')
    nact = loaded['B3'][1]
    assert list(selection) == ['all'] and predictions.pid.tolist() == sorted(nact.pid)
    assert predictions.pcr.isna().all() and predictions.p.between(0, 1).all()
    assert np.allclose(predictions.set_index('pid').p_b1, nact.set_index('pid').p_b1.loc[predictions.pid])
    assert inner.pcr.notna().all() and (inner.trial != 'nact').all()  # fitted on the study cohort alone


def test_nact_pilot_inputs_follow_hr_her2_and_ethnicity():
    clinical = pd.DataFrame({
        'patient_id': ['NACT_02', 'NACT_10', 'NACT_03', 'NACT_04', 'NACT_05', 'DUKE_001'],
        'dataset': ['NACT'] * 5 + ['DUKE'], 'hr': [1, 0, 0, np.nan, 1, 1], 'her2': [0, 0, 1, 0, np.nan, 0],
        'ethnicity': ['caucasian', 'african american', 'asian', np.nan, 'hispanic', 'caucasian'],
        'age': [40, 50, 60, 70, 45, 55], 'pcr': [1, 0, 1, 0, 1, 0],
        **{c: 0.0 for c in CHEMO}}).set_index('patient_id')
    table = external_table(clinical)
    assert table.key.tolist() == [10002, 10003, 10004, 10005, 10010] and 'pcr' not in table
    assert table.subtype.tolist() == ['hrpos_her2neg', 'her2pos', 'unknown', 'unknown', 'tnbc']
    assert table.race_white.tolist()[:2] + table.race_white.tolist()[3:] == [1, 0, 0, 0]
    assert table.race_black.tolist()[4] == 1 and table[['race_white', 'race_black']].iloc[2].isna().all()
    assert (table.trial == 'nact').all() and table.age.tolist() == [40, 60, 70, 45, 50]


def test_the_bundle_carries_nact_pilot_inputs_under_pseudonyms(tmp_path, cohort_and_folds):
    cohort, folds = cohort_and_folds
    nact = nact_inputs()
    write_tables(tmp_path / 'root', cohort, folds, nact)
    manifest = build_bundle.build(tmp_path / 'root', None, None, tmp_path / 'bundle')
    bundled = pd.read_csv(tmp_path / 'bundle' / 'tables' / EXTERNAL)
    assert manifest['external_patients'] == 12 and (bundled.pid == 'k' + bundled.key.astype(str)).all()
    assert {'pcr', 'mama_mia_id'}.isdisjoint(bundled.columns)
    run = tmp_path / 'run'  # an external run made on Kaggle
    run.mkdir()
    bundled[['pid', 'key']].assign(p=0.5).to_csv(run / 'predictions.csv', index=False)
    build_bundle.restore(run, tmp_path / 'root')
    assert pd.read_csv(run / 'predictions.csv').pid.tolist() == nact.pid.tolist()
