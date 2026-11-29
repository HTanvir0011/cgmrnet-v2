"""E1: stacked ensemble of the image models over B1 (protocol 5.5, amendment v1.1).

Run: python -m cgmr.ensemble [--analysis primary|loto|external] [--components B3 B5 B6 B7 B9 M2 M4]
     python -m cgmr.ensemble --replace M2=M2-REF M4=M4-REF --name E1-REF  (a sensitivity analysis, protocol 7.5)
Each component is read from <output-dir>/runs/<model>/<analysis>/ at the config it chose in each outer split. A
patient's image score is z_k = logit(p_k) - logit(p_B1) for the models built on B1 (B3, B7, B9, M2, M4) and
z_k = logit(p_k) for the image-only ones (B5, B6). In each outer split the stacker
    logit = logit(p_B1) + gamma[trial x subtype] + sum_k w_k z_k,   w_k >= 0,
with z standardised and an L2 penalty of 1 on w and gamma, is fitted by maximum likelihood on the components' pooled
inner-validation predictions and applied to their outer-test predictions. E1's own inner-validation predictions are
cross-fitted (inner fold r gets a stacker fitted on the other inner folds), so its inner C_strat can be compared with
the single models' in the representation choice. A component that has not been run is left out and logged. In the
external analysis the one stacker, fitted on the inner runs over all 1,427, predicts NACT-Pilot, whose strata it has
not seen (gamma 0).
Writes <output-dir>/runs/<name: E1>/<analysis>/{config.json, inner_predictions.csv, predictions.csv, selection.json}; as for
every model, outer-fold predictions are written but not summarised before gate 3.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .common import base_args, lock_run, save_json
from .metrics import strata_key

COMPONENTS = ['B3', 'B5', 'B6', 'B7', 'B9', 'M2', 'M4']
IMAGE_ONLY = {'B5', 'B6'}  # trained without B1's offset, so their logit is already an image score
PENALTY = 1.0
KEYS = ['pid', 'key', 'trial', 'subtype', 'pcr']


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Stacker:
    def _design(self, z, strata):
        onehot = (np.asarray(strata)[:, None] == np.asarray(self.levels)[None, :]).astype(float)
        return np.hstack([(z - self.mean) / self.sd, onehot])  # an unseen stratum gets gamma 0

    def fit(self, z, b, y, strata):
        self.mean, self.sd, self.levels = z.mean(0), z.std(0) + 1e-9, sorted(set(strata))
        x, y = self._design(z, strata), np.asarray(y, float)

        def loss(theta):
            eta = b + x @ theta
            return (np.sum(np.logaddexp(0, eta) - y * eta) + PENALTY / 2 * theta @ theta,
                    x.T @ (expit(eta) - y) + PENALTY * theta)

        bounds = [(0, None)] * z.shape[1] + [(None, None)] * len(self.levels)
        self.theta = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', bounds=bounds).x
        self.w = self.theta[:z.shape[1]]
        return self

    def predict(self, z, b, strata):
        return expit(b + self._design(z, strata) @ self.theta)


def load(run_dir):
    """A component's inner-validation rows at its chosen configs, and its outer-test predictions (or None)."""
    chosen = {k: str(v['chosen']) for k, v in json.loads((run_dir / 'selection.json').read_text()).items()}
    inner = pd.read_csv(run_dir / 'inner_predictions.csv')
    inner = inner[inner.config.astype(str) == inner.outer.astype(str).map(chosen)]
    test = run_dir / 'predictions.csv'
    return inner, (pd.read_csv(test) if test.exists() else None)


def assemble(parts, by):
    """One row per patient (and outer split / run) with every component's z and B1's logit."""
    merged, b1 = None, []
    for name, frame in parts.items():
        z = logit(frame.p) - (0 if name in IMAGE_ONLY else logit(frame.p_b1))
        cols = frame[KEYS + by].assign(**{f'z_{name}': z, f'b_{name}': logit(frame.p_b1)})
        merged = cols if merged is None else merged.merge(cols, on=KEYS + by, how='inner', validate='one_to_one')
        b1.append(f'b_{name}')
    if len(merged) != len(next(iter(parts.values()))):
        raise ValueError('components do not cover the same patients and runs')
    spread = (merged[b1].max(axis=1) - merged[b1].min(axis=1)).max()
    if spread > 1e-4:  # every runner refits the same B1 per run, so the pairing must agree
        raise ValueError(f"components disagree on B1's prediction (max logit gap {spread:.2g})")
    return merged.assign(b=merged[b1].mean(axis=1)).drop(columns=b1)


def stack(inner_parts, test_parts, analysis):
    names = list(inner_parts)
    zc = [f'z_{n}' for n in names]
    inner = assemble(inner_parts, ['outer', 'run'])
    test = assemble(test_parts, ['outer']) if test_parts else None
    rows, tests, selection = [], [], {}
    for outer, part in inner.groupby('outer', sort=False):
        z, b, y = part[zc].to_numpy(), part.b.to_numpy(), part.pcr.to_numpy()
        strata = strata_key(part.trial, part.subtype)
        crossfit = np.empty(len(part))
        for r in part.run.unique():
            m = (part.run == r).to_numpy()
            crossfit[m] = Stacker().fit(z[~m], b[~m], y[~m], strata[~m]).predict(z[m], b[m], strata[m])
        rows.append(part[KEYS + ['outer', 'run']].assign(p=crossfit, p_b1=expit(b), config='E1'))
        stacker = Stacker().fit(z, b, y, strata)
        selection[str(outer)] = {'chosen': 'E1', 'weights': dict(zip(names, np.round(stacker.w, 4).tolist()))}
        if test is not None:
            t = test[test.outer.astype(str) == str(outer)]
            p = stacker.predict(t[zc].to_numpy(), t.b.to_numpy(), strata_key(t.trial, t.subtype))
            tests.append(t[KEYS].assign(p=p, p_b1=expit(t.b), analysis=analysis, outer=outer, config='E1'))
    predictions = pd.concat(tests).sort_values('pid').reset_index(drop=True) if tests else None
    return predictions, pd.concat(rows).reset_index(drop=True), selection


def main():
    parser = base_args(__doc__)
    parser.add_argument('--analysis', default='primary', choices=['primary', 'loto', 'external'])
    parser.add_argument('--components', nargs='+', default=COMPONENTS, choices=COMPONENTS)
    parser.add_argument('--replace', nargs='+', default=[], metavar='COMPONENT=RUN',
                        help="read a component from another run folder, e.g. M4=M4-REF (sensitivity analyses, 7.5)")
    parser.add_argument('--name', default='E1', help='run folder, e.g. E1-REF')
    args = parser.parse_args()
    replace = dict(r.split('=', 1) for r in args.replace)
    if not set(replace) <= set(args.components) or (replace and args.name == 'E1'):
        parser.error('--replace names components in use, and a replaced E1 needs its own --name')
    runs = args.output_dir / 'runs'
    folder = {n: runs / replace.get(n, n) / args.analysis for n in args.components}
    found = [n for n in args.components if (folder[n] / 'inner_predictions.csv').exists()]
    missing = sorted(set(args.components) - set(found))
    if len(found) < 2:
        raise SystemExit(f'E1 needs at least two components; found {found}')
    out = runs / args.name / args.analysis
    lock_run(out, {'model': 'E1', 'name': args.name, 'analysis': args.analysis, 'components': found,
                   'missing': missing, 'replaced': replace, 'image_only': sorted(IMAGE_ONLY & set(found)),
                   'penalty': PENALTY})
    loaded = {n: load(folder[n]) for n in found}
    tests = {n: t for n, (_, t) in loaded.items()}
    predictions, inner, selection = stack({n: i for n, (i, _) in loaded.items()},
                                          tests if all(t is not None for t in tests.values()) else None,
                                          args.analysis)
    if predictions is not None:
        predictions.to_csv(out / 'predictions.csv', index=False)  # sealed: not summarised before gate 3
    inner.to_csv(out / 'inner_predictions.csv', index=False)
    save_json(out / 'selection.json', selection)
    print(f"E1 from {', '.join(found)}" + (f" (not run yet: {', '.join(missing)})" if missing else '') + f'; wrote {out}')


if __name__ == '__main__':
    main()
