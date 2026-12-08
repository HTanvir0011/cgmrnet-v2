"""Agreement of the 3D tumour size with the original segmentation (post hoc, descriptive; nothing refitted).

The study never predicts tumour size: B2's volume and longest diameter are measured on the 3D mesh built from the
expert mask (cgmr.geometry). This report asks how far that 3D size moves from the size of the mask it came from, and
from independent references, at every step of the pipeline:

  synthetic       spheres and ellipsoids of known volume and diameter, voxelised at each trial's median spacing
                  and run through the same mask -> mesh steps (truth known exactly)
  orig_vs_b2mesh  original expert mask (voxel count x spacing) against the unclosed mesh B2 reads
  orig_vs_m4mesh  original expert mask against the 2 mm-closed mesh Method 4 and B7 read
  proc_vs_b2mesh, proc_vs_m4mesh
                  the processed mask (largest component, holes filled, closed if so) against its own mesh: the
                  pre-declared volume check of protocol 7.3 (|error| <= 10%), now summarised
  meta_vs_orig, meta_vs_b2mesh
                  BreastDCEDL's tumour volume (an independent annotation of the same examinations) against the
                  MAMA-MIA expert mask and against B2's mesh
  expert_vs_auto  expert against automatic (nnU-Net, out of fold) mask volume, and expert against automatic mesh
  diam_*          longest diameter: closing (B2 mesh against M4 mesh) and segmentation (expert against automatic)

Volumes are compared on the log scale (Bland-Altman on log ratios, reported as % differences; ICC(A,1) and Lin's
CCC on log volume), because volume spans three orders of magnitude and its error grows with it. Diameters are
compared in mm. Every metric comes with a 95% percentile bootstrap CI over patients (2,000 resamples).

Run: python reports/size_agreement.py  -> <output-dir>/paper/size_agreement/
     agreement.csv (no patient rows), synthetic.csv, summary.json, FigS4_size_agreement.pdf/png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr import geometry as g  # noqa: E402
from cgmr.data import load_tables  # noqa: E402

TRIALS = {'duke': 'Duke', 'ispy1': 'I-SPY1', 'ispy2': 'I-SPY2', 'nact': 'NACT-Pilot'}
N_BOOT, SEED = 2000, 20261208
B2_GEOMETRY, M4_GEOMETRY, AUTO_GEOMETRY = 'mamamia-expert_default', 'mamamia-expert_default_close2', \
    'mamamia-auto_default'


# ---------------------------------------------------------------- agreement metrics

def icc_a1(a, b):
    """Two-way random, absolute agreement, single measure: McGraw and Wong ICC(A,1) = Shrout and Fleiss ICC(2,1)."""
    y = np.column_stack([a, b]).astype(float)
    n, k = y.shape
    grand = y.mean()
    ss_rows = k * ((y.mean(1) - grand) ** 2).sum()
    ss_cols = n * ((y.mean(0) - grand) ** 2).sum()
    ss_err = ((y - grand) ** 2).sum() - ss_rows - ss_cols
    ms_r, ms_c, ms_e = ss_rows / (n - 1), ss_cols / (k - 1), ss_err / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


def ccc(a, b):
    """Lin's concordance correlation coefficient (population moments)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cov = ((a - a.mean()) * (b - b.mean())).mean()
    return float(2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def point_metrics(ref, test, scale):
    """Agreement of test with ref. scale 'log' (volumes): % differences and log-scale ICC/CCC; 'mm' (diameters)."""
    ref, test = np.asarray(ref, float), np.asarray(test, float)
    pct = 100 * (test - ref) / ref
    out = {'n': len(ref), 'ref_median': float(np.median(ref)), 'test_median': float(np.median(test)),
           'bias_pct_median': float(np.median(pct)), 'bias_pct_mean': float(pct.mean()),
           'abs_err_pct_median': float(np.median(np.abs(pct))), 'abs_err_pct_mean': float(np.abs(pct).mean()),
           'within_5pct': float((np.abs(pct) <= 5).mean()), 'within_10pct': float((np.abs(pct) <= 10).mean()),
           'spearman': float(spearmanr(ref, test).statistic)}
    if scale == 'log':
        d = np.log(test) - np.log(ref)
        m, s = d.mean(), d.std(ddof=1)
        out.update({'ba_bias_pct': 100 * (np.exp(m) - 1), 'ba_loa_low_pct': 100 * (np.exp(m - 1.96 * s) - 1),
                    'ba_loa_high_pct': 100 * (np.exp(m + 1.96 * s) - 1),
                    'icc_a1': icc_a1(np.log(ref), np.log(test)), 'ccc': ccc(np.log(ref), np.log(test))})
    else:
        d = test - ref
        m, s = d.mean(), d.std(ddof=1)
        out.update({'ba_bias_mm': float(m), 'ba_loa_low_mm': float(m - 1.96 * s), 'ba_loa_high_mm': float(m + 1.96 * s),
                    'abs_err_mm_median': float(np.median(np.abs(d))), 'abs_err_mm_mean': float(np.abs(d).mean()),
                    'icc_a1': icc_a1(ref, test), 'ccc': ccc(ref, test)})
    return out


BOOTSTRAPPED = ('bias_pct_median', 'abs_err_pct_median', 'within_10pct', 'icc_a1', 'ccc', 'ba_bias_pct',
                'ba_loa_low_pct', 'ba_loa_high_pct', 'ba_bias_mm', 'ba_loa_low_mm', 'ba_loa_high_mm', 'abs_err_mm_median')


def agreement(ref, test, scale, rng):
    ref, test = np.asarray(ref, float), np.asarray(test, float)
    ok = np.isfinite(ref) & np.isfinite(test) & (ref > 0) & (test > 0)
    ref, test = ref[ok], test[ok]
    out = point_metrics(ref, test, scale)
    if len(ref) < 10:
        return out
    boots = [point_metrics(ref[i], test[i], scale) for i in rng.integers(0, len(ref), (N_BOOT, len(ref)))]
    for key in BOOTSTRAPPED:
        if key in out:
            values = np.array([b[key] for b in boots])
            out[f'{key}_lo'], out[f'{key}_hi'] = (float(v) for v in np.nanpercentile(values, [2.5, 97.5]))
    return out


# ---------------------------------------------------------------- patient-level sizes (stay in memory)

def sizes(root):
    cohort, _ = load_tables(root, external=True)
    geo = root / 'geometry'

    def mesh(folder, prefix):
        qa = pd.read_csv(geo / folder / 'mesh_qa.csv')
        qa = qa[qa.error.astype('string').fillna('') == ''].set_index('key')
        shape = pd.read_csv(geo / folder / 'shape_features.csv').set_index('key')
        return pd.DataFrame({f'{prefix}_mask_raw_ml': qa.vol_mask_ml, f'{prefix}_mask_proc_ml': qa.vol_voxel_mm3 / 1000,
                             f'{prefix}_mesh_ml': qa.vol_mesh_mm3 / 1000, f'{prefix}_diam_mm': shape.max_diameter_mm,
                             f'{prefix}_multifocal': qa.flag_multifocal.astype(bool)})

    table = cohort[['key', 'trial', 'tum_vol_meta']].set_index('key')
    table = table.join(mesh(B2_GEOMETRY, 'b2')).join(mesh(M4_GEOMETRY, 'm4')).join(mesh(AUTO_GEOMETRY, 'auto'))
    quality = pd.read_csv(root / 'quality' / 'mamamia-auto' / 'quality.csv')
    quality = quality[quality.error.astype('string').fillna('') == ''].set_index('key')
    table = table.join(quality[['expert_ml', 'auto_ml']])
    # the B2 and M4 geometries read the same expert mask: their raw volumes must match exactly
    both = table[['b2_mask_raw_ml', 'm4_mask_raw_ml']].dropna()
    assert np.allclose(both.b2_mask_raw_ml, both.m4_mask_raw_ml), 'B2 and M4 geometries read different masks'
    table = table.rename(columns={'b2_mask_raw_ml': 'orig_ml', 'b2_multifocal': 'multifocal'})
    # only the largest component is meshed, so a second focus >= 10% of it (the QA's multifocal flag) is left out
    table['orig_ml_unifocal'] = table.orig_ml.where(~table.multifocal.fillna(False).astype(bool))
    return table.reset_index()


COMPARISONS = [  # name, reference column, test column, scale, description
    ('orig_vs_b2mesh', 'orig_ml', 'b2_mesh_ml', 'log', 'Original expert mask vs 3D mesh (B2: volume and diameter)'),
    ('orig_vs_b2mesh_unifocal', 'orig_ml_unifocal', 'b2_mesh_ml', 'log',
     'Original expert mask vs 3D mesh (B2), masks without a second focus >= 10% of the largest'),
    ('orig_vs_m4mesh', 'orig_ml', 'm4_mesh_ml', 'log', 'Original expert mask vs 3D mesh after 2 mm closing (M4, B7)'),
    ('proc_vs_b2mesh', 'b2_mask_proc_ml', 'b2_mesh_ml', 'log', 'Processed mask vs its mesh (protocol 7.3 check), B2'),
    ('proc_vs_m4mesh', 'm4_mask_proc_ml', 'm4_mesh_ml', 'log', 'Processed mask vs its mesh (protocol 7.3 check), M4'),
    ('orig_vs_m4proc', 'orig_ml', 'm4_mask_proc_ml', 'log', 'Original mask vs largest component, filled and closed'),
    ('meta_vs_orig', 'tum_vol_meta', 'orig_ml', 'log', 'BreastDCEDL annotation vs MAMA-MIA expert mask'),
    ('meta_vs_b2mesh', 'tum_vol_meta', 'b2_mesh_ml', 'log', 'BreastDCEDL annotation vs 3D mesh (B2)'),
    ('expert_vs_auto_mask', 'expert_ml', 'auto_ml', 'log', 'Expert vs automatic (nnU-Net) mask volume'),
    ('expert_vs_auto_mesh', 'b2_mesh_ml', 'auto_mesh_ml', 'log', 'Expert vs automatic 3D mesh volume'),
    ('diam_b2_vs_m4', 'b2_diam_mm', 'm4_diam_mm', 'mm', 'Longest diameter: B2 mesh vs closed M4 mesh'),
    ('diam_expert_vs_auto', 'b2_diam_mm', 'auto_diam_mm', 'mm', 'Longest diameter: expert vs automatic mesh'),
]


def agreement_table(table, rng):
    rows = []
    study = table[table.trial != 'nact']
    groups = [('All (1,427)', study)] + [(TRIALS[t], table[table.trial == t]) for t in TRIALS]
    for name, ref, test, scale, text in COMPARISONS:
        for group, part in groups:
            pair = part[[ref, test]].dropna()
            if len(pair) < 3:
                continue
            rows.append({'comparison': name, 'description': text, 'group': group, 'scale': scale,
                         **agreement(pair[ref], pair[test], scale, rng)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- synthetic shapes with known size

SHAPES = [('sphere r5', (5, 5, 5)), ('sphere r10', (10, 10, 10)), ('sphere r20', (20, 20, 20)),
          ('ellipsoid 10x6x4', (10, 6, 4)), ('ellipsoid 20x12x8', (20, 12, 8)), ('ellipsoid 30x20x15', (30, 20, 15))]


def voxel_shape(semi, spacing, offset, rotation, margin=6.0):
    reach = max(semi) + margin
    axes = [np.arange(-reach, reach + 1e-9, s) + o for s, o in zip(spacing, offset)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1) @ rotation.T
    return ((grid / np.asarray(semi, float)) ** 2).sum(-1) <= 1


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def synthetic(table_spacing, rng, repeats=4):
    rows = []
    for trial, spacing in table_spacing.items():
        for name, semi in SHAPES:
            true_vol, true_diam = 4 / 3 * np.pi * np.prod(semi) / 1000, 2 * max(semi)
            for rep in range(repeats):
                offset = rng.uniform(-0.5, 0.5, 3) * np.asarray(spacing)  # sub-voxel position
                rotation = np.eye(3) if name.startswith('sphere') else random_rotation(rng)
                raw = voxel_shape(semi, spacing, offset, rotation)
                for setting, close in (('B2 mesh', 0), ('M4 mesh (closed)', 2.0)):
                    mask, _ = g.outer_margin_mask(g.close_mask(raw, spacing, close))
                    verts, faces = g.clean_mesh(*g.mask_to_mesh(mask, spacing))
                    shape = g.shape_features(verts, faces, mask, spacing, *g.vertex_curvature(verts, faces))
                    rows.append({'trial': TRIALS[trial], 'spacing_mm': 'x'.join(f'{s:.2f}' for s in spacing),
                                 'shape': name, 'repeat': rep, 'setting': setting, 'true_ml': true_vol,
                                 'mask_ml': raw.sum() * np.prod(spacing) / 1000, 'mesh_ml': shape['volume_mm3'] / 1000,
                                 'true_diam_mm': true_diam, 'mesh_diam_mm': shape['max_diameter_mm']})
    out = pd.DataFrame(rows)
    out['mask_err_pct'] = 100 * (out.mask_ml / out.true_ml - 1)
    out['mesh_err_pct'] = 100 * (out.mesh_ml / out.true_ml - 1)
    out['diam_err_mm'] = out.mesh_diam_mm - out.true_diam_mm
    out['diam_err_pct'] = 100 * out.diam_err_mm / out.true_diam_mm
    return out


def median_spacing(root):
    qa = pd.read_csv(root / 'geometry' / B2_GEOMETRY / 'mesh_qa.csv')
    return {t: tuple(float(v) for v in qa.loc[qa.trial == t, ['spacing_slice', 'spacing_row', 'spacing_col']].median())
            for t in TRIALS if (qa.trial == t).any()}


# ---------------------------------------------------------------- figure

def figure(table, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reports import bcr_figures as bf  # Arial 8 pt, NPG colours, the paper's save()

    from matplotlib.ticker import FixedLocator, NullLocator

    # (a) original expert mask -> B2's mesh, (b) -> the closed mesh of M4 and B7, (c) BreastDCEDL's annotation ->
    # B2's mesh, (d) expert -> automatic mask. Panel titles live in the caption (the paper's figure rules).
    panels = [('orig_ml', 'b2_mesh_ml'), ('orig_ml', 'm4_mesh_ml'), ('tum_vol_meta', 'b2_mesh_ml'), ('expert_ml', 'auto_ml')]
    ticks = [1 / 32, 1 / 16, 1 / 8, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 4, 8, 16, 32, 64]
    fig, axes = plt.subplots(2, 2, figsize=(bf.FULL, 95 * bf.MM), sharex=True)
    for ax, letter, (ref, test) in zip(axes.ravel(), 'abcd', panels):
        part = table[table.trial != 'nact'][[ref, test, 'multifocal']].dropna(subset=[ref, test])
        part = part[(part[ref] > 0) & (part[test] > 0)]
        mean, ratio = np.sqrt(part[ref] * part[test]), part[test] / part[ref]
        multi = part.multifocal.fillna(False).astype(bool)
        ax.scatter(mean[~multi], ratio[~multi], s=4, marker='o', color=bf.CYAN, alpha=0.6, linewidths=0,
                   label='One focus', rasterized=True)
        ax.scatter(mean[multi], ratio[multi], s=9, marker='^', color=bf.NAVY, alpha=0.9, linewidths=0,
                   label='Second focus ≥ 10% of the largest', rasterized=True)
        d = np.log(ratio)
        m, s = d.mean(), d.std(ddof=1)
        for value, style in ((m, '-'), (m - 1.96 * s, '--'), (m + 1.96 * s, '--')):
            ax.axhline(np.exp(value), color=bf.INK, ls=style, lw=0.7)
        ax.axhline(1, color=bf.GRID, lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.set_yscale('log', base=2)
        low, high = min(ratio.min(), np.exp(m - 1.96 * s)), max(ratio.max(), np.exp(m + 1.96 * s))
        shown = [t for t in ticks if low / 1.1 <= t <= high * 1.1]
        if len(shown) > 7:  # wide panels (other annotations): powers of four, none at the panel's top edge
            shown = [t for t in (1 / 16, 1 / 4, 1, 4, 16) if low / 1.1 <= t <= high]
        ax.yaxis.set_major_locator(FixedLocator(shown))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(['0' if t == 1 else f'{100 * (t - 1):+.0f}'.replace('-', '−') for t in shown])
        ax.set_ylim(low / 1.15, high * 1.15)
        ax.set_ylabel('Difference (%)')
        bf.label(ax, letter)
    for ax in axes[1]:
        ax.set_xlabel('Mean of the two volumes (mL, geometric)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, markerscale=1.6, handletextpad=0.2, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    bf.save(fig, out, 'FigS4_size_agreement')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--no-synthetic', action='store_true')
    args = parser.parse_args()
    out = args.output_dir / 'paper' / 'size_agreement'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    table = sizes(args.output_dir)
    result = agreement_table(table, rng)
    result.to_csv(out / 'agreement.csv', index=False)
    study = table[table.trial != 'nact']
    change = 100 * (study.b2_mesh_ml / study.orig_ml - 1)  # original expert mask -> B2's mesh
    multi = study.multifocal.fillna(False).astype(bool)
    summary = {'patients_study': len(study), 'n_boot': N_BOOT, 'seed': SEED,
               'geometries': {'B2': B2_GEOMETRY, 'M4': M4_GEOMETRY, 'auto': AUTO_GEOMETRY},
               'orig_vs_b2mesh': {
                   'multifocal_patients': int(multi.sum()),
                   'multifocal_change_pct_median': float(change[multi].median()),
                   'multifocal_change_pct_min': float(change[multi].min()),
                   'beyond_10pct': int((change.abs() > 10).sum()),
                   'beyond_10pct_multifocal': int((change.abs() > 10)[multi].sum()),
                   'unifocal_abs_change_pct_max': float(change[~multi].abs().max()),
                   'mesh_vs_own_mask_abs_pct_max': float((100 * (study.b2_mesh_ml / study.b2_mask_proc_ml - 1)).abs().max())}}
    if not args.no_synthetic:
        syn = synthetic(median_spacing(args.output_dir), rng)
        syn.to_csv(out / 'synthetic.csv', index=False)
        summary['synthetic'] = syn.groupby('setting').agg(
            mask_abs_err_pct_max=('mask_err_pct', lambda x: float(x.abs().max())),
            mesh_abs_err_pct_median=('mesh_err_pct', lambda x: float(x.abs().median())),
            mesh_abs_err_pct_max=('mesh_err_pct', lambda x: float(x.abs().max())),
            diam_abs_err_mm_median=('diam_err_mm', lambda x: float(x.abs().median())),
            diam_abs_err_mm_max=('diam_err_mm', lambda x: float(x.abs().max()))).to_dict('index')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    figure(table, out)
    cols = ['comparison', 'group', 'n', 'bias_pct_median', 'abs_err_pct_median', 'within_10pct', 'ba_bias_pct',
            'ba_loa_low_pct', 'ba_loa_high_pct', 'icc_a1', 'ccc', 'ba_bias_mm', 'abs_err_mm_median']
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(result[[c for c in cols if c in result]].round(3).to_string(index=False))
    print(json.dumps(summary.get('synthetic', {}), indent=1))


if __name__ == '__main__':
    main()
