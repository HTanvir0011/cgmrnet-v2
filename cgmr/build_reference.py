"""Reference statistics for the trial-leakage sensitivity analysis with reference-normalised kinetic maps (protocol
7.5): per patient, the quartiles of wash-in, washout and SER over the crop's non-tumour tissue whose pre-contrast
signal reaches the kinetic maps' denominator floor (so the maps there come from signal, not from the floor), and of
SER over the enhancing part of it (wash-in >= 0.1, where SER is defined). No labels.

Run: python -m cgmr.build_reference (see cgmr.sources for the patients and images)
Writes <output-dir>/reference/<source>/{config.json, kinetic_reference.csv, summary.json}.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import geometry as g
from . import sources
from .common import base_args, lock_run, save_json


def reference_statistics(maps, tissue, tumour, pre):
    """Quartiles of each map over the reference voxels: tissue outside the tumour with pre-contrast signal at or
    above the denominator floor; SER also over the enhancing reference voxels."""
    reference = tissue & ~tumour & (np.abs(pre) >= g.denominator_floor(pre, tissue))
    enhancing = reference & (maps['washin'] >= 0.1)
    row = {'reference_voxels': int(reference.sum()), 'enhancing_voxels': int(enhancing.sum()),
           'ser_plateau_share': float((maps['ser'][reference] == 1).mean())}  # SER set to 1 for lack of enhancement
    for name, where in [*((m, reference) for m in g.MAPS), ('ser_enhancing', enhancing)]:
        q = np.percentile(maps[name.split('_')[0]][where], [25, 50, 75]) if where.any() else [np.nan] * 3
        row.update({f'{name}_p25': q[0], f'{name}_median': q[1], f'{name}_p75': q[2]})
    return row


def process(job):
    row, source = job
    started = time.time()
    record = {'pid': row.pid, 'key': int(row.key), 'trial': row.trial, 'error': ''}
    try:
        images, raw, spacing = sources.load(row, source)
        maps, tissue = g.kinetic_maps(*images)
        record.update(reference_statistics(maps, tissue, raw.astype(bool), images[0]))
    except Exception as error:  # one bad case must not stop the batch; it is logged in the table
        record['error'] = f'{type(error).__name__}: {error}'
    record['seconds'] = round(time.time() - started, 2)
    return record


def main():
    parser = base_args(__doc__)
    sources.add_args(parser)
    args = parser.parse_args()
    pairs = sources.jobs(args)
    out = args.output_dir / 'reference' / args.mask_source
    lock_run(out, {'step': 'build_reference', 'trials': args.trials, 'mask_source': args.mask_source,
                   'patients': len(pairs)})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        table = pd.DataFrame(list(pool.map(process, pairs, chunksize=2)))
    table.to_csv(out / 'kinetic_reference.csv', index=False)
    summary = {'patients': len(table), 'errors': int((table.error != '').sum()),
               'seconds_per_patient_median': float(table.seconds.median())}
    save_json(out / 'summary.json', summary)
    print(summary)
    if summary['errors']:
        print(table.loc[table.error != '', ['pid', 'error']].to_string())


if __name__ == '__main__':
    main()
