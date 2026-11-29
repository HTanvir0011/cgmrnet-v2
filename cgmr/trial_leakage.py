"""Trial-leakage test (protocol 7.5): can the trial be predicted from the kept shape features, Method 4's embeddings
or the kinetic maps? An AUC above 0.65 calls for that input's pre-declared sensitivity analysis: isotropic 1 mm
resampling before meshing (shape features, Method 4) or reference-normalised kinetic maps (kinetic maps).

Classifier: multinomial L2 logistic regression on standardised features, C from B1's grid by inner 5-fold log loss
within the training part. AUC: macro one-vs-one over the three trials (Hand and Till 2001) on out-of-fold
probabilities, with each trial's one-vs-rest AUC alongside.
- shape: B7's ten stable features (sizes on a log scale) for every patient with a shape row; out of fold over the
  fold table; 95% CI from 2,000 resamples of patients within trial, the classifiers held fixed
- kinetic maps: mean, SD, p10, p50, p90 of wash-in, washout and SER in the tumour (Method 2's voxel sample) and in
  each tissue shell (0-3, 3-6, 6-10 mm): 60 values; as for shape
- Method 4: every fit has its own embedding space, so each fit at its outer split's chosen config (20 fits) is
  tested on its own validation and outer-test folds, which it never trained on, each half predicted from the other;
  the mean AUC over the fits decides
No pCR label or prediction is read.

Run: python -m cgmr.trial_leakage --geometry <closed expert geometry> --habitat-geometry <Method 2's geometry>
         --stable <B7's stable_features.json> --m4-run <output-dir>/runs/M4/primary
Writes <output-dir>/trial_leakage/<name>/{config.json, trial_leakage.json}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import PredefinedSplit, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .b1_clinical import GRID_C
from .baselines import load_shape
from .common import base_args, lock_run, save_json
from .data import load_tables
from .geometry import normalise_kinetics, normalise_shells, reference_centre_scale, region_descriptor

THRESHOLD = 0.65
N_BOOT = 2000
SENSITIVITY = {'shape': 'isotropic 1 mm resampling before meshing', 'method4': 'isotropic 1 mm resampling before meshing',
               'kinetic_maps': 'reference-normalised kinetic maps'}


def trial_probabilities(x, trial, fold):
    """Out-of-fold trial probabilities, columns in sorted trial order: each fold from a classifier fit on the rest."""
    model = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=GRID_C, l1_ratios=(0,), cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='neg_log_loss',
        max_iter=5000, use_legacy_attributes=False))  # l1_ratio 0: pure L2
    return cross_val_predict(model, np.asarray(x, float), trial, cv=PredefinedSplit(fold), method='predict_proba')


def aucs(trial, proba):
    classes = np.unique(trial)
    return {'auc': roc_auc_score(trial, proba, multi_class='ovo', labels=classes),
            'one_vs_rest': {t: roc_auc_score(trial == t, proba[:, i]) for i, t in enumerate(classes)}}


def pooled_test(x, trial, fold, n_boot=N_BOOT):
    """Out of fold over the fold table, with a 95% percentile CI from resampling patients within trial."""
    proba = trial_probabilities(x, trial, fold)
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(trial == t) for t in np.unique(trial)]
    boot = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        boot.append(roc_auc_score(trial[i], proba[i], multi_class='ovo'))
    return dict(aucs(trial, proba), ci=np.percentile(boot, [2.5, 97.5]).tolist(), patients=len(trial),
                features=x.shape[1])


def kinetic_features(geometry, keys, reference=None):
    """Mean, SD, p10, p50, p90 of each kinetic map in the tumour and in each tissue shell: 60 values per patient.
    `reference` (centre, scale per patient) gives them from the reference-normalised maps (REF, protocol 7.5)."""
    rows = []
    for i, key in enumerate(keys):
        with np.load(Path(geometry) / 'habitat_inputs' / f'{key}.npz') as z:
            voxels, shells = z['kinetics'].astype(np.float32), z['shells']
        if reference is not None:
            voxels, shells = (f(x, reference[0][i], reference[1][i]) for f, x in
                              ((normalise_kinetics, voxels), (normalise_shells, shells)))
        rows.append(np.r_[region_descriptor(voxels, 1.0)[1:], shells[:, 1:].ravel()])  # tissue fraction: not kinetic
    return np.asarray(rows)


def embedding_test(run_dir, cohort, folds):
    """Each fit at its outer split's chosen config: its validation and outer-test folds, each predicted from the other."""
    chosen = {o: s['chosen'] for o, s in json.loads((Path(run_dir) / 'selection.json').read_text()).items()}
    with np.load(Path(run_dir) / 'embeddings.npz') as z:
        e = {f: z[f] for f in z.files}
    trial, fold = dict(zip(cohort.key, cohort.trial)), dict(zip(cohort.key, folds.cv_fold))
    fits = []
    for outer, config in chosen.items():
        for run in sorted(set(e['run'][(e['outer'] == outer) & (e['config'] == config)])):
            m = (e['outer'] == outer) & (e['run'] == run) & (e['config'] == config)
            keys, part = e['key'][m], e['part'][m]
            expected = np.where(part == 'val', int(run), int(outer))
            size = sum(f in (int(run), int(outer)) for f in fold.values())
            right_folds = all(fold.get(k) == f for k, f in zip(keys, expected))
            if len(set(keys)) != len(keys) or len(keys) != size or not right_folds:
                raise ValueError(f'outer {outer} run {run}: the fit does not hold its validation and test folds once each')
            y = np.array([trial[k] for k in keys])
            proba = trial_probabilities(e['z'][m], y, (part == 'test').astype(int))
            fits.append(dict(aucs(y, proba), outer=outer, run=run, config=config, patients=len(keys)))
    values = [f['auc'] for f in fits]
    return {'auc': float(np.mean(values)), 'range': [min(values), max(values)],
            'one_vs_rest': {t: float(np.mean([f['one_vs_rest'][t] for f in fits])) for t in fits[0]['one_vs_rest']},
            'features': e['z'].shape[1], 'fits': fits}


def main():
    parser = base_args(__doc__)
    parser.add_argument('--geometry', type=Path, required=True, help="the closed expert geometry: B7's shape features")
    parser.add_argument('--habitat-geometry', type=Path, required=True,
                        help="Method 2's geometry: habitat_inputs/ with the tumour voxels and shells")
    parser.add_argument('--stable', type=Path, required=True, help="B7's stable_features.json")
    parser.add_argument('--m4-run', type=Path, required=True, help="Method 4's run folder: embeddings.npz, selection.json")
    parser.add_argument('--kinetic-reference', type=Path, default=None,
                        help='kinetic_reference.csv: the kinetic maps reference-normalised (sensitivity analysis)')
    parser.add_argument('--name', default='main', help='output subfolder (a sensitivity analysis reruns the test)')
    args = parser.parse_args()
    out = args.output_dir / 'trial_leakage' / args.name
    lock_run(out, {'test': 'trial_leakage', 'threshold': THRESHOLD, 'grid_C': GRID_C, 'n_boot': N_BOOT,
                   **{k: str(getattr(args, k)) for k in ('geometry', 'habitat_geometry', 'stable', 'm4_run',
                                                         'kinetic_reference')}})
    cohort, folds = load_tables(args.output_dir)
    trial, fold = cohort.trial.to_numpy(), folds.cv_fold.to_numpy()
    reference = None
    if args.kinetic_reference:
        reference = reference_centre_scale(pd.read_csv(args.kinetic_reference).set_index('key').loc[cohort.key])
    shape = load_shape(args.geometry)[json.loads(args.stable.read_text())['features']].reindex(cohort.key)
    has = shape.notna().all(axis=1).to_numpy()  # a mesh excluded from the shape analyses has no row
    results = {'shape': pooled_test(shape.to_numpy()[has], trial[has], fold[has]),
               'kinetic_maps': pooled_test(kinetic_features(args.habitat_geometry, cohort.key, reference), trial, fold),
               'method4': embedding_test(args.m4_run, cohort, folds)}
    for name, r in results.items():
        r['exceeds_threshold'] = bool(r['auc'] > THRESHOLD)
        r['sensitivity_analysis'] = SENSITIVITY[name] if r['exceeds_threshold'] else None
        spread = f"CI {r['ci'][0]:.3f}-{r['ci'][1]:.3f}" if 'ci' in r else f"fits {r['range'][0]:.3f}-{r['range'][1]:.3f}"
        per_trial = ', '.join(f'{t} {v:.3f}' for t, v in r.get('one_vs_rest', {}).items())
        print(f"{name}: AUC {r['auc']:.3f} ({spread}) {per_trial} -> {r['sensitivity_analysis'] or 'below 0.65'}")
    save_json(out / 'trial_leakage.json', results)


if __name__ == '__main__':
    main()
