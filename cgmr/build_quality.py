"""Segmentation quality (protocol 7.6): automatic vs expert masks as 3D Dice, HD95 and ASSD in mm, per trial.

Run: python -m cgmr.build_quality --mask-source mamamia-auto (see cgmr.sources for the patients and masks)
Writes <output-dir>/quality/<source>/{quality.csv, summary.json}. The masks are compared as they come, in the expert
mask's window; dice_main compares them after the pipeline's outer-margin step (largest component, cavities filled).
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage

from . import geometry as g
from . import mamamia, sources
from .common import base_args, lock_run, save_json


def surface(mask):
    return mask & ~ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1))


def directed(a, b, spacing):
    """Distance in mm from every surface voxel of a to the nearest surface voxel of b."""
    return ndimage.distance_transform_edt(~surface(b), sampling=spacing)[surface(a)]


def compare(expert, auto, spacing):
    dice = 2 * (expert & auto).sum() / (expert.sum() + auto.sum())
    if not auto.any():
        return {'dice': 0.0, 'hd95_mm': np.nan, 'assd_mm': np.nan, 'missed': True}
    ea, ae = directed(expert, auto, spacing), directed(auto, expert, spacing)
    return {'dice': float(dice), 'hd95_mm': float(max(np.percentile(ea, 95), np.percentile(ae, 95))),
            'assd_mm': float(np.concatenate([ea, ae]).mean()), 'missed': False}


def process(job):
    row, (_, root, masks) = job
    started = time.time()
    record = {'pid': row.pid, 'key': int(row.key), 'trial': row.trial, 'error': ''}
    try:
        expert, auto, _, spacing = mamamia.load_masks(root, row.mama_mia_id, masks)
        voxel_ml = float(np.prod(spacing)) / 1000
        record.update(compare(expert, auto, spacing), expert_ml=expert.sum() * voxel_ml, auto_ml=auto.sum() * voxel_ml)
        main_expert = g.outer_margin_mask(expert)[0]
        main_auto = g.outer_margin_mask(auto)[0] if auto.any() else auto
        record['dice_main'] = float(2 * (main_expert & main_auto).sum() / (main_expert.sum() + main_auto.sum()))
    except Exception as error:  # one bad case must not stop the batch; it is logged in quality.csv
        record['error'] = f'{type(error).__name__}: {error}'
    record['seconds'] = round(time.time() - started, 2)
    return record


def main():
    parser = base_args(__doc__)
    sources.add_args(parser)
    args = parser.parse_args()
    if args.mask_source != 'mamamia-auto':
        parser.error('compare the automatic masks: --mask-source mamamia-auto')
    jobs = sources.jobs(args)
    out = args.output_dir / 'quality' / args.mask_source
    lock_run(out, {'step': 'build_quality', 'trials': args.trials, 'mask_source': args.mask_source, 'patients': len(jobs)})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        table = pd.DataFrame(list(pool.map(process, jobs, chunksize=4)))
    table.to_csv(out / 'quality.csv', index=False)
    ok = table[table.error == '']
    by_trial = ok.groupby('trial').agg(patients=('key', 'size'), missed=('missed', 'sum'), dice_median=('dice', 'median'),
                                       dice_main_median=('dice_main', 'median'), hd95_mm_median=('hd95_mm', 'median'),
                                       assd_mm_median=('assd_mm', 'median'))
    save_json(out / 'summary.json', {'patients': len(table), 'errors': int((table.error != '').sum()),
                                     'by_trial': by_trial.to_dict('index'),
                                     'seconds_per_patient_median': float(table.seconds.median())})
    print(by_trial.round(3).to_string())
    if (table.error != '').any():
        print(table.loc[table.error != '', ['pid', 'error']].to_string())


if __name__ == '__main__':
    main()
