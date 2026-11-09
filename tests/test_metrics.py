import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cgmr.data import assign_folds, split_plan
from cgmr.metrics import auc, average_precision, bootstrap_delta, stratified_auc


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.round(rng.random(300), 1)  # many ties
    assert abs(auc(y, p) - roc_auc_score(y, p)) < 1e-12
    assert abs(average_precision(y, p) - average_precision_score(y, p)) < 1e-12


def test_stratified_auc_ignores_between_stratum_order():
    y = np.array([0, 1, 0, 1])
    strata = np.array(['a', 'a', 'b', 'b'])
    assert stratified_auc(y, np.array([.1, .2, .7, .8]), strata) == 1.0
    # a score that only knows the stratum ranks nothing inside it
    assert stratified_auc(y, np.array([.1, .1, .7, .7]), strata) == 0.5


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    strata = rng.choice(['a', 'b', 'c'], 400)
    p_good = y + rng.normal(0, 1, 400)
    out = bootstrap_delta(y, p_good, rng.random(400), strata, n_boot=300)
    assert out['ci_low'] <= out['estimate'] <= out['ci_high'] and out['estimate'] > 0


def test_folds_and_plans_are_disjoint():
    rng = np.random.default_rng(2)
    n = 600
    cohort = pd.DataFrame({'pid': [f'p{i}' for i in range(n)], 'key': range(n),
                           'trial': rng.choice(['ispy2', 'duke', 'ispy1'], n),
                           'subtype': rng.choice(['tnbc', 'her2pos'], n), 'pcr': rng.integers(0, 2, n)})
    folds = assign_folds(cohort)
    assert folds.cv_fold.value_counts().max() - folds.cv_fold.value_counts().min() <= 6
    for analysis in ['primary', 'loto', 'external']:
        tested = np.zeros(n, int)
        for outer, run, train, val, test in split_plan(folds, analysis):
            assert not (train & val).any()
            if test is not None:
                assert not (train & test).any() and not (val & test).any()
        if analysis != 'external':
            for outer in dict.fromkeys(o for o, *_ in split_plan(folds, analysis)):
                test = next(t for o, _, _, _, t in split_plan(folds, analysis) if o == outer)
                tested += test
            assert (tested == 1).all()  # every patient is tested exactly once
