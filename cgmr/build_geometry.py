"""Phase 1 geometry: masks -> meshes, QA, shape features, surface profiles (Method 4) and voxel inputs (Method 2).

Run: python -m cgmr.build_geometry [--setting remesh07 --robustness] (see cgmr.sources for the patients and images)
Writes <output-dir>/geometry/<source>_<setting>[_close<mm>]/: mesh_qa.csv, shape_features.csv, shells.csv,
surface_profiles/<key>.npz, habitat_inputs/<key>.npz, meshes/<pid>.ply (for figures; no model reads them).
"""
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from . import geometry as g
from . import sources
from .common import base_args, lock_run, save_json

SETTINGS = {
    'default': {'edge_mm': 1.0, 'smooth_steps': 10},
    'remesh07': {'edge_mm': 0.7, 'smooth_steps': 10},
    'remesh15': {'edge_mm': 1.5, 'smooth_steps': 10},
    'smooth30': {'edge_mm': 1.0, 'smooth_steps': 30},
    'smooth0': {'edge_mm': 1.0, 'smooth_steps': 0},
    'erode1': {'edge_mm': 1.0, 'smooth_steps': 10},
    'dilate1': {'edge_mm': 1.0, 'smooth_steps': 10},
    'iso1mm': {'edge_mm': 1.0, 'smooth_steps': 10},
}
MASK_EDGE = {'erode1': -1, 'dilate1': 1}  # robustness settings that move the mask edge by one voxel
RESAMPLE_MM = {'iso1mm': 1.0}  # trial-leakage sensitivity analysis (protocol 7.5): isotropic voxels before meshing


def process(job):
    row, source, out, setting, close_mm = job
    started = time.time()
    record = {'pid': row.pid, 'key': int(row.key), 'trial': row.trial, 'error': ''}
    try:
        images, raw, spacing = sources.load(row, source)
        record.update(spacing_slice=float(spacing[0]), spacing_row=float(spacing[1]), spacing_col=float(spacing[2]))
        record['vol_mask_ml'] = float(raw.sum() * np.prod(spacing) / 1000)
        record['tum_vol_meta'] = float(getattr(row, 'tum_vol_meta', np.nan))  # BreastDCEDL's volume; not on Kaggle
        # a mask on the border of the volume or crop is a truncated tumour (MinCrop pilot: all 3 spacing outliers)
        record['touches_crop_border'] = bool(raw[[0, -1]].any() or raw[:, [0, -1]].any() or raw[:, :, [0, -1]].any())
        if setting in RESAMPLE_MM:  # everything after this sees the resampled phases, mask and spacing
            images, raw, spacing = g.resample_isotropic(images, raw, spacing, RESAMPLE_MM[setting])
        mask, second = g.outer_margin_mask(g.close_mask(g.move_edge(raw, MASK_EDGE.get(setting, 0)), spacing, close_mm))
        verts, faces = g.clean_mesh(*g.mask_to_mesh(mask, spacing), **SETTINGS[setting])
        qa = g.mesh_qa(verts, faces, mask, spacing, second)
        record['repair_rounds'] = 1
        if not (qa['closed_edge_manifold'] and qa['vertex_manifold']):  # protocol 7.3: repair once more
            verts, faces = g.repair_mesh(verts, faces)
            qa = g.mesh_qa(verts, faces, mask, spacing, second)
            record['repair_rounds'] = 2
        record.update(qa)
        # still not watertight and edge-manifold: excluded from the shape analyses (no shape row, so B7 imputes it
        # and the ICCs leave it out); the surface and voxel inputs sample the image and are kept (DECISIONS)
        record['excluded_shape'] = not qa['closed_edge_manifold']
        k1, k2 = g.vertex_curvature(verts, faces)
        shape = None if record['excluded_shape'] else \
            {'pid': row.pid, 'key': int(row.key), **g.shape_features(verts, faces, mask, spacing, k1, k2)}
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
    sources.add_args(parser)
    parser.add_argument('--setting', default='default', choices=sorted(SETTINGS))
    parser.add_argument('--skip-missing', action='store_true',
                        help='breastdcedl: drop patients whose files are not extracted (pilots)')
    parser.add_argument('--robustness', action='store_true', help='only the 200-patient robustness sample')
    parser.add_argument('--close-mm', type=float, default=0,
                        help='topology contingency (protocol 7.2): close the mask with a ball of this radius first')
    args = parser.parse_args()
    pairs = sources.jobs(args, robustness=args.robustness, skip_missing=args.skip_missing)
    out = args.output_dir / 'geometry' / (f'{args.mask_source}_{args.setting}' +
                                          (f'_close{args.close_mm:g}' if args.close_mm else ''))
    for sub in ('surface_profiles', 'habitat_inputs', 'meshes'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    lock_run(out, {'step': 'build_geometry', 'trials': args.trials, 'mask_source': args.mask_source,
                   'setting': args.setting, **SETTINGS[args.setting], 'mask_edge': MASK_EDGE.get(args.setting, 0),
                   'resample_mm': RESAMPLE_MM.get(args.setting), 'close_mm': args.close_mm,
                   'robustness_sample': args.robustness, 'channels': g.CHANNELS,
                   'offsets_mm': g.OFFSETS_MM, 'curvature_scale_mm': g.CURVATURE_SCALE_MM, 'patients': len(pairs)})
    jobs = [(row, source, out, args.setting, args.close_mm) for row, source in pairs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, jobs, chunksize=2))
    qa = pd.DataFrame([r for r, _, _ in results])
    qa.to_csv(out / 'mesh_qa.csv', index=False)
    pd.DataFrame([s for _, s, _ in results if s]).to_csv(out / 'shape_features.csv', index=False)
    pd.DataFrame([x for _, _, rows_ in results for x in rows_]).to_csv(out / 'shells.csv', index=False)
    ok = qa[qa.error == '']
    summary = {'patients': len(qa), 'errors': int((qa.error != '').sum()),
               'seconds_per_patient_median': float(qa.seconds.median())}
    if len(ok):
        ratio = (ok.vol_mask_ml / ok.tum_vol_meta).dropna()  # BreastDCEDL's volume is known on the laptop only
        summary.update({
            'pass_qa': int(ok.pass_qa.sum()), 'repaired_twice': int((ok.repair_rounds == 2).sum()),
            'excluded_shape': int(ok.excluded_shape.sum()), 'flag_topology': int(ok.flag_topology.sum()),
            'flag_multifocal': int(ok.flag_multifocal.sum()),
            'touches_crop_border': int(ok.touches_crop_border.sum()),
            'vol_err_pct_median_abs': float(ok.vol_err_pct.abs().median()),
            'volume_check_ratio_median': float(ratio.median()),
            'volume_check_within_15pct': float(((ratio - 1).abs() <= 0.15).mean()),
            'outward_fraction_min': float(ok.outward_fraction.min()),
            'valid_minus4_mean': float(ok.valid_minus4.mean()), 'valid_minus2_mean': float(ok.valid_minus2.mean()),
        })
    save_json(out / 'summary.json', summary)
    for key, value in summary.items():
        print(f'{key:30s} {value}')
    if summary['errors']:
        print(qa.loc[qa.error != '', ['pid', 'error']].to_string())


if __name__ == '__main__':
    main()
