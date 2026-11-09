import numpy as np
import pandas as pd
import pytest

from cgmr.data import CHEMO, assign_folds


@pytest.fixture
def cohort_and_folds():
    """80 synthetic patients in 2 trials x 3 subtypes, with B1's clinical columns and the fold table."""
    n, rng = 80, np.random.default_rng(0)
    subtype = rng.choice(['tnbc', 'her2pos', 'hrpos_her2neg'], n)
    cohort = pd.DataFrame({
        'pid': [f'p{i:03d}' for i in range(n)], 'key': np.arange(n), 'trial': rng.choice(['ispy2', 'duke'], n),
        'subtype': subtype, 'pcr': rng.integers(0, 2, n), 'age': rng.normal(50, 10, n),
        'race_white': rng.integers(0, 2, n).astype(float), 'race_black': 0.0,
        'hr': (subtype == 'hrpos_her2neg').astype(float), 'her2': (subtype == 'her2pos').astype(float)})
    for column in CHEMO:
        cohort[column] = np.nan
    return cohort, assign_folds(cohort)
