"""H2, the key secondary hypothesis (protocol sections 1 and 4): LOTO's test per held-out trial and NACT-Pilot's
descriptive dC_strat, run once at gate 3 after the LOTO and external runs (section 9).

The final pipeline is chosen as in the primary analysis (section 5.5, cgmr.primary_test.choose) from each analysis's
own inner runs: per held-out trial in LOTO, once in the external analysis (trained on all 1,427).
  loto      per held-out trial, dC_strat = C_strat(final pipeline) - C_strat(B1's LOTO run), pairs inside the
            trial's subtypes; 95% percentile CI and p from N_BOOT resamples inside subtype x pCR cells (seed 0); Holm
            over the three trials. Consistency: dC_strat > 0 in at least 2 of 3 trials. The pooled dC_strat over the
            three held-out trials (the form of B1's disclosed LOTO C_strat) is listed with its CI, untested.
  external  on NACT-Pilot, dC_strat against B1's external run, with its CI; descriptive, so no p.

Run: python -m cgmr.h2_test --analysis loto|external           -> the choice, from inner predictions only, and a
         check that the chosen held-out files hold every test patient once, in B1's split, with B1's IDs and paired
         prediction; their p column is not read, nor are NACT-Pilot's labels
     python -m cgmr.h2_test --analysis loto|external --unseal  -> the test, at gate 3; NACT-Pilot's labels are read
         here, and only here, from MAMA-MIA's clinical table (--clinical)
Writes <output-dir>/h2/<analysis>/{config.json, final_pipeline.json} and, with --unseal, predictions.csv and
h2_test.json (LOTO also loto.csv).
"""
from pathlib import Path

import pandas as pd

from .common import base_args, lock_run, save_json
from .data import TRIAL_ORDER
from .metrics import bootstrap_delta, strata_key, summary
from .primary_test import IDS, check, choose, final_predictions
from .secondary import holm, pairs

N_BOOT = 2000


def compare(final, b1, n_boot):
    """dC_strat of the final pipeline against B1's run on the same patients, and each one's summary."""
    ref = b1.set_index('pid').loc[final.pid, 'p'].to_numpy()
    y = final.pcr.to_numpy()
    d = bootstrap_delta(y, final.p, ref, strata_key(final.trial, final.subtype), n_boot=n_boot, seed=0)
    return d, summary(y, final.p, final.trial, final.subtype), summary(y, ref, final.trial, final.subtype)


def loto_test(final, b1, n_boot=N_BOOT):
    rows = []
    for trial in TRIAL_ORDER:
        part = final[final.trial == trial]
        d, f, b = compare(part, b1, n_boot)
        rows.append({'trial': trial, 'model': part.model.iloc[0], 'patients': len(part), 'pcr': f['pcr'],
                     'pairs': pairs(part), 'c_strat': f['c_strat'], 'c_strat_b1': b['c_strat'],
                     'delta': d['estimate'], 'ci_low': d['ci_low'], 'ci_high': d['ci_high'], 'p': d['p']})
    table = pd.DataFrame(rows)
    table['p_holm'] = holm(table.p)
    d, f, b = compare(final, b1, n_boot)
    del d['p']  # the pooled row summarises the three, it is not a fourth test
    above = int((table.delta > 0).sum())
    return table, {'trials_above_0': above, 'consistent': above >= 2, 'trials': table.to_dict('records'),
                   'pooled': {'delta_c_strat': d, 'final': f, 'b1': b}}


def external_test(final, b1, n_boot=N_BOOT):
    d, f, b = compare(final, b1, n_boot)
    del d['p']  # descriptive (section 4)
    return {'pairs': pairs(final), 'delta_c_strat': d, 'final': f, 'b1': b}


def nact_labels(final, clinical):
    """NACT-Pilot's pCR from MAMA-MIA's clinical table, read only when the test runs; a patient without one sits out."""
    pcr = pd.read_excel(clinical, sheet_name='dataset_info', usecols=['patient_id', 'pcr']).set_index('patient_id').pcr
    final = final.assign(pcr=pcr.reindex(final.pid).to_numpy())
    known = final.pcr.notna()
    if not final.pcr[known].isin([0, 1]).all():
        raise ValueError('pCR must be 0 or 1')
    return final[known].astype({'pcr': int}).reset_index(drop=True), int((~known).sum())


def main():
    parser = base_args(__doc__)
    parser.add_argument('--analysis', required=True, choices=['loto', 'external'])
    parser.add_argument('--unseal', action='store_true', help='gate 3: read the held-out predictions and run the test')
    parser.add_argument('--clinical', type=Path, default=None,
                        help="external: MAMA-MIA's clinical_and_imaging_info.xlsx, read only with --unseal "
                             '(default: <data-root>/mama_mia/)')
    args = parser.parse_args()
    runs, out = args.output_dir / 'runs', args.output_dir / 'h2' / args.analysis
    lock_run(out, {'test': 'h2', 'analysis': args.analysis, 'unsealed': args.unseal, 'n_boot': N_BOOT})
    selection = choose(runs, args.analysis)
    save_json(out / 'final_pipeline.json', selection)
    for outer, s in selection.items():
        print(f"{outer}: {s['chosen']} by {s['margin']:.4f}  "
              f"{({n: round(v, 4) for n, v in s['inner_c_strat'].items()})}")
    b1 = pd.read_csv(runs / 'B1' / args.analysis / 'predictions.csv')
    final = final_predictions(runs, selection, IDS + ['p_b1'] + (['p'] if args.unseal else []), args.analysis)
    check(final, b1)
    if not args.unseal:
        print(f"checked: {len(final)} held-out patients, each once, in B1's split, with B1's IDs and paired "
              'prediction; their predictions were not read (--unseal at gate 3)')
        return
    if args.analysis == 'loto':
        table, result = loto_test(final, b1, N_BOOT)
        table.to_csv(out / 'loto.csv', index=False)
        print(table.round(3).to_string(index=False))
        d = result['pooled']['delta_c_strat']
        print(f"dC_strat > 0 in {result['trials_above_0']} of 3 held-out trials "
              f"({'consistent' if result['consistent'] else 'not consistent'}); pooled {d['estimate']:+.3f} "
              f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
    else:
        clinical = args.clinical or args.data_root / 'mama_mia' / 'clinical_and_imaging_info.xlsx'
        final, unlabelled = nact_labels(final, clinical)
        result = dict(external_test(final, b1, N_BOOT), unlabelled=unlabelled)
        d = result['delta_c_strat']
        print(f"NACT-Pilot: {len(final)} patients ({result['final']['pcr']} with pCR, {result['pairs']} pairs; "
              f"{unlabelled} without a label): C_strat {result['final']['c_strat']:.3f} vs B1 "
              f"{result['b1']['c_strat']:.3f}, dC_strat {d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] "
              '(descriptive)')
    final.to_csv(out / 'predictions.csv', index=False)
    save_json(out / 'h2_test.json', result)


if __name__ == '__main__':
    main()
