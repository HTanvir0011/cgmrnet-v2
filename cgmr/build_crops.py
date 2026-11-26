"""B5 and B6 inputs (protocol 5.1): the 3 largest tumour slices as RGB (pre, early, late) at 224 x 224, and a
64 mm cube at 1 mm around the tumour's centre of mass. Both share one intensity scale per patient across the three
phases (0.5th to 99.5th percentile of the 256 x 256 in-plane volume), so enhancement between phases is kept.

Run: python -m cgmr.build_crops (see cgmr.sources for the patients and images)
Writes <output-dir>/crops/<source>/<key>.npz holding 'slices' (uint8 [3, 3, 224, 224]) and 'cube'
(float16 [3, 64, 64, 64]), plus log.csv.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage

from . import geometry as g
from . import sources
from .common import base_args, lock_run

SLICES, SIDE, CUBE_MM = 3, 224, 64


def scale_phases(phases):
    stack = np.stack(phases).astype(np.float32)
    lo, hi = np.percentile(stack, [0.5, 99.5])
    return np.clip((stack - lo) / max(hi - lo, 1e-6), 0, 1)


def largest_slices(scaled, mask):
    """[slices, phases, 224, 224] uint8; the largest slice repeats when fewer than 3 slices hold tumour."""
    area = mask.sum((1, 2))
    order = np.argsort(-area, kind='stable')[:SLICES]
    order = np.r_[order[area[order] > 0], np.repeat(order[0], SLICES)][:SLICES]
    rgb = scaled[:, order].transpose(1, 0, 2, 3)
    rgb = ndimage.zoom(rgb, (1, 1, SIDE / rgb.shape[2], SIDE / rgb.shape[3]), order=1)
    return np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def tumour_cube(scaled, mask, spacing):
    """[phases, 64, 64, 64] float16 sampled at 1 mm around the centre of mass; outside the crop is 0."""
    centre = ndimage.center_of_mass(mask)
    offsets = np.arange(CUBE_MM) - CUBE_MM / 2 + 0.5
    grid = np.stack(np.meshgrid(*[c + offsets / s for c, s in zip(centre, spacing)], indexing='ij'))
    return np.stack([ndimage.map_coordinates(p, grid, order=1, cval=0.0) for p in scaled]).astype(np.float16)


def process(job):
    row, source, out = job
    started = time.time()
    record = {'pid': row.pid, 'key': int(row.key), 'error': ''}
    try:
        images, raw, spacing = sources.load(row, source)
        mask, _ = g.outer_margin_mask(raw)
        if not mask.any():
            raise ValueError('empty mask')
        scaled = scale_phases(images)
        np.savez_compressed(out / f'{int(row.key)}.npz', slices=largest_slices(scaled, mask),
                            cube=tumour_cube(scaled, mask, spacing))
    except Exception as error:  # one bad case must not stop the batch; it is logged in log.csv
        record['error'] = f'{type(error).__name__}: {error}'
    record['seconds'] = round(time.time() - started, 2)
    return record


def main():
    parser = base_args(__doc__)
    sources.add_args(parser)
    args = parser.parse_args()
    pairs = sources.jobs(args)
    out = args.output_dir / 'crops' / args.mask_source
    lock_run(out, {'step': 'build_crops', 'trials': args.trials, 'mask_source': args.mask_source,
                   'patients': len(pairs), 'slices': SLICES, 'side': SIDE, 'cube_mm': CUBE_MM})
    jobs = [(row, source, out) for row, source in pairs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        log = pd.DataFrame(list(pool.map(process, jobs, chunksize=4)))
    log.to_csv(out / 'log.csv', index=False)
    print(f"{len(log)} patients, {int((log.error != '').sum())} errors, "
          f"{log.seconds.median():.1f} s per patient (median); wrote {out}")
    if (log.error != '').any():
        print(log.loc[log.error != '', ['pid', 'error']].to_string())


if __name__ == '__main__':
    main()
