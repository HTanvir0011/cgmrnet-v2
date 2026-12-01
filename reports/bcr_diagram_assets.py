"""Image elements for the paper's two diagrams (workflow, architecture), drawn from one example tumour.

The example is the I-SPY2 tumour of median volume used before (paper_figures.example_key); no patient ID appears in
any image. The MRI thumbnails come from the BreastDCEDL MinCrop copy of the same examination (pre-contrast, early and
late phases, and the early-minus-pre subtraction) at the slice where the tumour is largest; the mesh and the surface
points come from the study's closed expert geometry. Everything is written as transparent PNG at 600 dpi.

Run: python reports/bcr_diagram_assets.py --out C:/BDCL/paper_BCR/figures_source/assets
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr import mincrop  # noqa: E402
from cgmr.geometry import CHANNELS  # noqa: E402

# NPG colours (the paper guide's palette); the sequential map runs navy -> cyan -> light teal -> salmon -> red
NAVY, CYAN, TEAL, RED, SALMON, LTEAL, DRED = '#3C5488', '#4DBBD5', '#00A087', '#E64B35', '#F39B7F', '#91D1C2', '#DC0000'
NPG_SEQ = LinearSegmentedColormap.from_list('npg', [NAVY, CYAN, LTEAL, SALMON, RED, DRED])
COL = {c: i for i, c in enumerate(CHANNELS)}


def example(root):
    shape = pd.read_csv(root / 'geometry' / 'mamamia-expert_default_close2' / 'shape_features.csv')
    cohort = pd.read_csv(root / 'tables' / 'cohort.csv')
    shape = shape[['key', 'volume_mm3']].merge(cohort[['key', 'trial']], on='key')
    part = shape[shape.trial == 'ispy2'].dropna(subset=['volume_mm3'])
    key = int(part.iloc[(part.volume_mm3 - part.volume_mm3.median()).abs().argsort().iloc[0]].key)
    row = cohort[cohort.key == key].iloc[0]
    return key, row['pid'], row


def read_ply(path):
    """Vertices and triangular faces of an ASCII or binary little-endian PLY (as written by PyMeshLab)."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(path))
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def save(fig, path, crop=True):
    fig.savefig(path, dpi=600, transparent=True, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    if crop:  # trim the empty 3D axes area to the drawn pixels
        from PIL import Image
        img = Image.open(path)
        box = img.getchannel('A').getbbox()
        if box:
            pad = 12
            img.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, img.width),
                      min(box[3] + pad, img.height))).save(path)


def mri_thumbnails(data_root, cohort_row, out, size=96):
    cohort = pd.DataFrame([cohort_row])
    index = mincrop.build_index(data_root, cohort)
    (pre, early, late), mask = mincrop.paths_for(index, cohort.iloc[0])
    vols = mincrop.phases([pre, early, late])
    m = mincrop.binary_mask(mask)
    z = int(np.argmax(m.sum((1, 2))))
    cy, cx = (int(round(v)) for v in np.argwhere(m[z]).mean(0))
    half = size // 2
    sl = (slice(max(cy - half, 0), max(cy - half, 0) + size), slice(max(cx - half, 0), max(cx - half, 0) + size))
    lo, hi = np.percentile(np.stack([v[z] for v in vols]), [0.5, 99.5])
    images = {'mri_pre': vols[0][z], 'mri_early': vols[1][z], 'mri_late': vols[2][z]}
    for name, img in images.items():
        fig = plt.figure(figsize=(1.0, 1.0))
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
        ax.imshow(np.clip((img[sl] - lo) / (hi - lo), 0, 1), cmap='gray', interpolation='lanczos')
        save(fig, out / f'{name}.png')
    sub = np.clip(vols[1][z] - vols[0][z], 0, None)[sl]
    fig = plt.figure(figsize=(1.0, 1.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.imshow(sub / np.percentile(sub, 99.5), cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
    save(fig, out / 'mri_subtraction.png')
    print('MRI slice', z, 'of', vols[0].shape[0])


def mesh_render(verts, faces, out, name, colour='#A9B8DA', elev=18, azim=-60):
    fig = plt.figure(figsize=(1.6, 1.6))
    ax = fig.add_axes([0, 0, 1, 1], projection='3d'); ax.set_axis_off()
    tri = verts[faces][:, :, ::-1]  # (z, y, x) -> (x, y, z)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    view = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
                     np.cos(np.radians(elev)) * np.sin(np.radians(azim)), np.sin(np.radians(elev))])
    light = view + np.array([0.3, 0.2, 0.6]); light /= np.linalg.norm(light)
    shade = 0.30 + 0.70 * np.abs(normals @ light)  # two-sided: the axis swap flips the winding
    base = np.array(matplotlib.colors.to_rgb(colour))
    coll = Poly3DCollection(tri, facecolors=np.clip(base[None] * shade[:, None], 0, 1), edgecolors='none')
    ax.add_collection3d(coll)
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo, zoom=1.25)
    ax.view_init(elev=elev, azim=azim)
    save(fig, out / f'{name}.png')


def points_render(feats, out, name, values, cmap, rays=0, elev=18, azim=-60, size=1.3):
    p = feats[:, [COL['p_x'], COL['p_y'], COL['p_z']]]
    n = feats[:, [COL['n_x'], COL['n_y'], COL['n_z']]]
    fig = plt.figure(figsize=(1.6, 1.6))
    ax = fig.add_axes([0, 0, 1, 1], projection='3d'); ax.set_axis_off()
    ax.scatter(*p.T, c=values, cmap=cmap, s=size, linewidths=0, depthshade=False)
    if rays:
        view = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
                         np.cos(np.radians(elev)) * np.sin(np.radians(azim)), np.sin(np.radians(elev))])
        facing = np.flatnonzero(n @ view > 0.6)
        rng = np.random.default_rng(3)
        for i in rng.choice(facing, min(rays, len(facing)), replace=False):
            d = np.array([-4, -2, 0, 2, 4, 6, 8])[:, None]
            seg = p[i] + d * n[i]
            ax.plot(*seg[[0, -1]].T, color='#0b0b0b', lw=0.6)
            ax.scatter(*seg.T, color='#0b0b0b', s=2.5, linewidths=0, depthshade=False)
    lo, hi = p.min(0) - 3, p.max(0) + 3
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo, zoom=1.25)
    ax.view_init(elev=elev, azim=azim)
    save(fig, out / f'{name}.png')


def profile_plot(feats, out):
    d = [-4, -2, 0, 2, 4, 6, 8]
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 6})
    fig, ax = plt.subplots(figsize=(1.25, 0.85))
    for m, colour in (('washin', RED), ('washout', NAVY), ('ser', TEAL)):
        v = feats[:, [COL[f'{m}_{x:+d}'] for x in d]]
        med = np.median(v, 0)
        ax.plot(d, med, color=colour, lw=1.0, marker='o', ms=1.8)
    ax.axvline(0, color='#8a8984', lw=0.5, ls='--')
    ax.set_xticks([-4, 0, 4, 8])
    ax.tick_params(length=1.5, width=0.4, pad=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(0.4)
    ax.set_yticks([])
    save(fig, out / 'profiles.png')


def attention_points(root, meta_file, out):
    """The pooling image of Fig. 2: the surface points of the pCR example of Fig. 7 coloured by the retrained
    network's attention weights (reports/xai_method4.py)."""
    import json
    key = json.loads(Path(meta_file).read_text())['keys'][0]
    pts = np.load(root / 'paper' / 'xai' / 'test_points.npz')
    att = pts['attention'][list(pts['key']).index(key)].astype(float)
    feats = np.load(root / 'geometry' / 'mamamia-expert_default_close2' / 'surface_profiles' / f'{key}.npz')['features']
    lo, hi = np.percentile(att, [2, 98])
    points_render(feats.astype(float), out, 'points_attention', np.clip((att - lo) / (hi - lo), 0, 1), NPG_SEQ)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--data-root', type=Path, default=Path('C:/BDCL/data/extracted'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--attention-from', type=Path, default=None,
                        help="Fig5_xai.json from bcr_figures.py: render only the attention image of its pCR example")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.attention_from:
        attention_points(args.root, args.attention_from, args.out)
        return
    key, pid, row = example(args.root)
    geometry = args.root / 'geometry' / 'mamamia-expert_default_close2'
    feats = np.load(geometry / 'surface_profiles' / f'{key}.npz')['features'].astype(float)
    verts, faces = read_ply(geometry / 'meshes' / f"{row['mama_mia_id']}.ply")
    mesh_render(verts, faces, args.out, 'mesh')
    points_render(feats, args.out, 'points_washin', feats[:, COL['washin_+0']], NPG_SEQ)
    points_render(feats, args.out, 'points_rays', np.full(len(feats), 0.25), LinearSegmentedColormap.from_list(
        'g', ['#8491B4', '#8491B4']), rays=9, size=1.6)
    profile_plot(feats, args.out)
    try:
        mri_thumbnails(args.data_root, row, args.out)
    except Exception as error:  # the MinCrop copy is optional; the diagrams then use the mesh only
        print('no MRI thumbnails:', error)
    print('example key', key, '->', args.out)


if __name__ == '__main__':
    main()
