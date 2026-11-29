"""Cohort table, fold table and the split plans every model runs through (protocol sections 2-3).

Run: python -m cgmr.data   -> writes <output-dir>/tables/{cohort,folds,cohort_summary}.csv
"""
import numpy as np
import pandas as pd

from .common import base_args, save_json

TRIALS = {'spy2': 'ispy2', 'spy1': 'ispy1', 'duke': 'duke'}
TRIAL_ORDER = ['ispy2', 'duke', 'ispy1']
SUBTYPES = {'HRposHER2neg': 'hrpos_her2neg', 'HER2pos': 'her2pos', 'TripleNeg': 'tnbc'}
CHEMO = ['chemo_anthra_taxane', 'chemo_anti_her2', 'chemo_platinum_parp',
         'chemo_immunotherapy', 'chemo_other_targeted']
N_FOLDS = 5
FOLD_SEED = 2026
NACT_KEY = 10000  # NACT-Pilot (external) keys are 10000 + case number, apart from the study keys 0-1449
EXTERNAL = 'external.csv'  # NACT-Pilot's model inputs, written by cgmr.mamamia; no label (protocol 3)


def build_cohort(metadata_csv, v1_audit_csv):
    meta = pd.read_csv(metadata_csv)
    assert meta.pid.is_unique
    audit = pd.read_csv(v1_audit_csv, usecols=['pid', 'classification_eligible'])
    eligible = set(audit.pid[audit.classification_eligible.astype(bool)])
    df = meta[meta.pid.isin(eligible)]
    assert len(df) == len(eligible), 'eligible patients missing from the metadata'
    assert df.pCR.isin([0, 1]).all()
    cohort = pd.DataFrame({
        'pid': df.pid,
        'trial': df.dataset.map(TRIALS),
        'pcr': df.pCR.astype(int),
        'age': df.age,
        'race_white': df.race_white,
        'race_black': df.race_black,
        'hr': df.HR,
        'her2': df.HER2,
        'subtype': df.HR_HER2_STATUS.map(SUBTYPES).fillna('unknown'),
        'spacing_z': df.slice_thick,
        'spacing_xy': df.xy_spacing,
        'n_z': df.n_z,
        'acq_pre': df.pre.astype(int),
        'acq_early': df.post_early.astype(int),
        'acq_late': df.post_late.astype(int),
        'tum_vol_meta': df.tum_vol,
        'breastdcedl_mask': df.dataset.isin(['spy1', 'spy2']),
    })
    for column in CHEMO:
        cohort[column] = np.nan  # filled from MAMA-MIA agents (protocol section 2)
    assert cohort.trial.notna().all() and cohort[['spacing_z', 'spacing_xy']].notna().all().all()
    cohort = cohort.sort_values('pid').reset_index(drop=True)
    cohort.insert(1, 'key', np.arange(len(cohort)))  # integer key used in the Kaggle bundle
    return cohort


def assign_folds(cohort, n_folds=N_FOLDS, seed=FOLD_SEED):
    """Each trial x subtype x pCR cell is spread evenly over the folds."""
    rng = np.random.default_rng(seed)
    cells = (cohort.trial + '|' + cohort.subtype + '|' + cohort.pcr.astype(str)).to_numpy()
    fold = np.empty(len(cohort), int)
    for cell in sorted(set(cells)):
        idx = rng.permutation(np.flatnonzero(cells == cell))
        # a random start stops small cells from always filling fold 0
        fold[idx] = (rng.integers(n_folds) + np.arange(len(idx))) % n_folds
    return pd.DataFrame({'pid': cohort.pid, 'key': cohort.key, 'trial': cohort.trial, 'cv_fold': fold})


def robustness_sample(cohort, n=200, seed=FOLD_SEED):
    """Patients for the geometry robustness study (protocol 7.4): each trial in proportion to its size."""
    rng = np.random.default_rng(seed)
    share = cohort.trial.value_counts().reindex(TRIAL_ORDER) * n / len(cohort)
    take = np.floor(share).astype(int)
    take[(share - take).sort_values(ascending=False).index[:n - take.sum()]] += 1  # largest remainders
    return sorted(np.concatenate([rng.choice(cohort.pid[cohort.trial == t], k, replace=False) for t, k in take.items()]))


def split_plan(folds, analysis):
    """Yields (outer, run, train, val, test) boolean masks. External patients (cv_fold -1, NACT-Pilot) are only ever
    the external analysis's test; without them its test is None."""
    cv = folds.cv_fold.to_numpy()
    trial = folds.trial.to_numpy()
    external = cv < 0
    if external.any() and analysis != 'external':
        raise ValueError(f'external patients are tested in the external analysis only, not in {analysis}')
    if analysis == 'primary':
        for f in range(N_FOLDS):
            test = cv == f
            for r in range(N_FOLDS):
                if r != f:
                    yield f, r, ~test & (cv != r), cv == r, test
    elif analysis == 'loto':
        for t in TRIAL_ORDER:
            test = trial == t
            for r in range(N_FOLDS):
                yield t, r, ~test & (cv != r), ~test & (cv == r), test
    elif analysis == 'external':
        for r in range(N_FOLDS):
            yield 'all', r, ~external & (cv != r), cv == r, external if external.any() else None
    else:
        raise ValueError(analysis)


def load_tables(root, external=False):
    """The study cohort: once cgmr.mamamia has run, patients without a MAMA-MIA case (no mask) are left out of every
    model (protocol section 2); the folds keep their assignments. external=True appends NACT-Pilot's patients
    (tables/external.csv) without labels and with cv_fold -1, as the external analysis's test (protocol 3)."""
    cohort = pd.read_csv(root / 'tables' / 'cohort.csv')
    folds = pd.read_csv(root / 'tables' / 'folds.csv')
    assert (cohort.pid.to_numpy() == folds.pid.to_numpy()).all()
    if 'mama_mia_id' in cohort:
        keep = cohort.mama_mia_id.notna().to_numpy()
        cohort, folds = cohort[keep].reset_index(drop=True), folds[keep].reset_index(drop=True)
    if external:
        nact = pd.read_csv(root / 'tables' / EXTERNAL)
        if 'pcr' in nact:  # NACT-Pilot is opened once, by cgmr.h2_test at gate 3; no model sees its labels
            raise ValueError(f'{EXTERNAL} must not hold labels')
        cohort = pd.concat([cohort, nact], ignore_index=True)
        folds = pd.concat([folds, nact[['pid', 'key', 'trial']].assign(cv_fold=-1)], ignore_index=True)
    return cohort, folds


def main():
    parser = base_args(__doc__)
    parser.add_argument('--metadata', default=None)
    parser.add_argument('--v1-audit', default=None)
    args = parser.parse_args()
    cohort = build_cohort(args.metadata or args.data_root / 'BreastDCEDL_metadata_min_crop.csv',
                          args.v1_audit or args.data_root / 'v1_classification_df.csv')
    folds = assign_folds(cohort)
    out = args.output_dir / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out / 'cohort.csv', index=False)
    folds.to_csv(out / 'folds.csv', index=False)
    table = cohort.groupby(['trial', 'subtype']).pcr.agg(patients='size', pcr='sum')
    table['pairs'] = table.pcr * (table.patients - table.pcr)
    table.to_csv(out / 'cohort_summary.csv')
    pairs = table.groupby('trial').pairs.sum()
    save_json(out / 'cohort_summary.json', {
        'patients': len(cohort), 'pcr': int(cohort.pcr.sum()),
        'patients_by_trial': cohort.trial.value_counts().to_dict(),
        'within_stratum_pairs_by_trial': pairs.to_dict(),
        'pair_share_by_trial': (pairs / pairs.sum()).round(4).to_dict(),
        'fold_sizes': folds.cv_fold.value_counts().sort_index().to_dict(),
    })
    print(table.to_string())
    print('fold sizes', folds.cv_fold.value_counts().sort_index().to_dict())
    print('pair share', (pairs / pairs.sum()).round(3).to_dict())


if __name__ == '__main__':
    main()
