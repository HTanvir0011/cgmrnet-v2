"""Phase 1 geometry: masks -> meshes, QA, shape features, surface profiles (Method 4) and voxel inputs (Method 2).

Run: python -m cgmr.build_geometry --trials ispy1 --mask-source breastdcedl
Writes <output-dir>/geometry/<source>_<setting>/: mesh_qa.csv, shape_features.csv, shells.csv,
surface_profiles/<key>.npz, habitat_inputs/<key>.npz, meshes/<pid>.ply (laptop only; meshes stay off Kaggle).
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import geometry as g
from . import mincrop
from .common import base_args, lock_run, save_json
from .data import robustness_sample

SETTINGS = {
    'default': {'edge_mm': 1.0, 'smooth_steps': 10},
    'remesh07': {'edge_mm': 0.7, 'smooth_steps': 10},
    'remesh15': {'edge_mm': 1.5, 'smooth_steps': 10},
    'smooth30': {'edge_mm': 1.0, 'smooth_steps': 30},
    'smooth0': {'edge_mm': 1.0, 'smooth_steps': 0},
    'erode1': {'edge_mm': 1.0, 'smooth_steps': 10},
    'dilate1': {'edge_mm': 1.0, 'smooth_steps': 10},
}
MASK_EDGE = {'erode1': -1, 'dilate1': 1}  # robustness settings that move the mask edge by one voxel
MASK_SOURCES = ['breastdcedl']  # MAMA-MIA automatic and expert masks join here once downloaded


def process(job):
    row, phase_paths, mask_file, out, setting = job
    started = time.time()
    record = {'pid': row.pid, 'key': int(row.key), 'trial': row.trial, 'error': ''}
    try:
        if mask_file is None or None in phase_paths:
            raise FileNotFoundError('mask or phase file missing from the extracted archives')
        spacing = mincrop.spacing(row)
        raw = mincrop.binary_mask(mask_file)
        record['vol_mask_ml'] = float(raw.sum() * np.prod(spacing) / 1000)
        record['tum_vol_meta'] = float(row.tum_vol_meta)
        # MinCrop also crops in z; a mask on the crop border is a truncated tumour (pilot: all 3 spacing outliers)
        record['touches_crop_border'] = bool(raw[[0, -1]].any() or raw[:, [0, -1]].any() or raw[:, :, [0, -1]].any())
        mask, second = g.outer_margin_mask(g.move_edge(raw, MASK_EDGE.get(setting, 0)))
        verts, faces = g.clean_mesh(*g.mask_to_mesh(mask, spacing), **SETTINGS[setting])
        record.update(g.mesh_qa(verts, faces, mask, spacing, second))
        k1, k2 = g.vertex_curvature(verts, faces)
        shape = {'pid': row.pid, 'key': int(row.key), **g.shape_features(verts, faces, mask, spacing, k1, k2)}
        images = mincrop.phases(phase_paths)
        if images[0].shape != raw.shape:
            raise ValueError(f'mask shape {raw.shape} differs from phase shape {images[0].shape}')
        maps, tissue = g.kinetic_maps(*images)
        pts, nrm, vid, outward = g.surface_points(verts, faces, mask, spacing, seed=int(row.key))
        values, flags = g.surface_profiles(maps, mask, pts, nrm, spacing)
        si, cv = g.shape_index_curvedness(k1[vid], k2[vid])
        centroid = np.argwhere(mask).mean(0) * np.asarray(spacing)
        features = g.point_features(values, flags, si, cv, nrm, pts, centroid)
        tumour, shells = g.voxel_inputs(maps, mask, tissue, spacing, seed=int(row.key))
        if not np.isfinite(features).all() or not np.isfinite(shells).all():
            raise FloatingPointError('non-finite geometry output')
        np.savez_compressed(out / 'surface_profiles' / f'{int(row.key)}.npz',
                            features=features.astype(np.float16), vertex_ids=vid.astype(np.int32))
        np.savez_compressed(out / 'habitat_inputs' / f'{int(row.key)}.npz', kinetics=tumour, shells=shells)
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
        o3d.io.write_triangle_mesh(str(out / 'meshes' / f'{row.pid}.ply'), mesh)
        record.update(outward_fraction=outward, valid_minus4=float(flags[:, 0].mean()),
                      valid_minus2=float(flags[:, 1].mean()), tumour_voxels=int(mask.sum()))
        shell_rows = [{'pid': row.pid, 'key': int(row.key), 'shell': f'{lo}-{hi}mm',
                       **dict(zip(['fraction'] + [f'{m}_{s}' for m in g.MAPS for s in ('mean', 'sd', 'p10', 'p50', 'p90')], vals))}
                      for (lo, hi), vals in zip(g.SHELLS_MM, shells)]
    except Exception as error:  # one bad case must not stop the batch; it is logged in mesh_qa.csv
        record['error'] = f'{type(error).__name__}: {error}'
        shape, shell_rows = None, []
    record['seconds'] = round(time.time() - started, 2)
    return record, shape, shell_rows


def main():
    parser = base_args(__doc__)
    parser.add_argument('--trials', nargs='+', default=['ispy1'])
    parser.add_argument('--mask-source', default='breastdcedl', choices=MASK_SOURCES)
    parser.add_argument('--setting', default='default', choices=sorted(SETTINGS))
    parser.add_argument('--extracted', type=Path, default=None)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--skip-missing', action='store_true',
                        help='drop patients whose files are not extracted (pilots); a full run logs them as errors')
    parser.add_argument('--robustness', action='store_true', help='only the 200-patient robustness sample')
    args = parser.parse_args()
    extracted = args.extracted or args.data_root / 'extracted'
    cohort = pd.read_csv(args.output_dir / 'tables' / 'cohort.csv')
    rows = cohort[cohort.trial.isin(args.trials)]
    if args.robustness:
        rows = rows[rows.pid.isin(robustness_sample(cohort))]
    if args.mask_source == 'breastdcedl':
        rows = rows[rows.breastdcedl_mask]
    rows = rows.head(args.limit) if args.limit else rows
    out = args.output_dir / 'geometry' / f'{args.mask_source}_{args.setting}'
    for sub in ('surface_profiles', 'habitat_inputs', 'meshes'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    lock_run(out, {'step': 'build_geometry', 'trials': args.trials, 'mask_source': args.mask_source,
                   'setting': args.setting, **SETTINGS[args.setting], 'mask_edge': MASK_EDGE.get(args.setting, 0),
                   'robustness_sample': args.robustness, 'channels': g.CHANNELS,
                   'offsets_mm': g.OFFSETS_MM, 'curvature_scale_mm': g.CURVATURE_SCALE_MM, 'patients': len(rows)})
    index = mincrop.build_index(extracted, cohort)
    # itertuples() rows cannot be pickled into worker processes; plain namespaces can
    jobs = [(row, *mincrop.paths_for(index, row), out, args.setting)
            for row in (SimpleNamespace(**r) for r in rows.to_dict('records'))]
    if args.skip_missing:
        jobs = [j for j in jobs if j[2] is not None and None not in j[1]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, jobs, chunksize=2))
    qa = pd.DataFrame([r for r, _, _ in results])
    qa.to_csv(out / 'mesh_qa.csv', index=False)
    pd.DataFrame([s for _, s, _ in results if s]).to_csv(out / 'shape_features.csv', index=False)
    pd.DataFrame([x for _, _, rows_ in results for x in rows_]).to_csv(out / 'shells.csv', index=False)
    ok = qa[qa.error == '']
    ratio = ok.vol_mask_ml / ok.tum_vol_meta
    summary = {
        'patients': len(qa), 'errors': int((qa.error != '').sum()),
        'pass_qa': int(ok.pass_qa.sum()), 'flag_topology': int(ok.flag_topology.sum()),
        'flag_multifocal': int(ok.flag_multifocal.sum()),
        'vol_err_pct_median_abs': float(ok.vol_err_pct.abs().median()),
        'spacing_check_ratio_median': float(ratio.median()),
        'spacing_check_within_15pct': float(((ratio - 1).abs() <= 0.15).mean()),
        'outward_fraction_min': float(ok.outward_fraction.min()),
        'valid_minus4_mean': float(ok.valid_minus4.mean()), 'valid_minus2_mean': float(ok.valid_minus2.mean()),
        'seconds_per_patient_median': float(qa.seconds.median()),
    }
    save_json(out / 'summary.json', summary)
    for key, value in summary.items():
        print(f'{key:30s} {value}')
    if summary['errors']:
        print(qa.loc[qa.error != '', ['pid', 'error']].to_string())


if __name__ == '__main__':
    main()
