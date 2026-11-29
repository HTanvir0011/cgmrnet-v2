"""3D tumour geometry: mask -> mesh in mm -> QA, shape features, kinetic surface profiles (protocol 5.3, 5.4, 7).

All coordinates stay in array axis order (z, y, x), in millimetres. Voxel index = mm / spacing.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes

OFFSETS_MM = (-4, -2, 0, 2, 4, 6, 8)
MAPS = ('washin', 'washout', 'ser')
CHANNELS = ([f'{m}_{d:+d}' for m in MAPS for d in OFFSETS_MM]
            + ['valid_-4', 'valid_-2', 'shape_index', 'curvedness', 'n_z', 'n_y', 'n_x', 'p_z', 'p_y', 'p_x'])
SHELLS_MM = ((0, 3), (3, 6), (6, 10))
assert len(CHANNELS) == 31


def largest_component(mask):
    # face (6-) connectivity, the foreground connectivity marching cubes uses, so the kept component meshes as one surface
    labels, n = ndimage.label(mask)
    if not n:
        raise ValueError('empty mask')
    sizes = np.bincount(labels.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    second = float(sizes[order[1]] / sizes[order[0]]) if n > 1 else 0.0
    return labels == order[0] + 1, second


def outer_margin_mask(raw):
    """Largest component with enclosed cavities filled: the outer tumour margin is the surface of interest.

    Real enhancement-based masks are spongy (Euler characteristic down to -1250 in the pilot); closing
    would fix topology only by adding 5-11% volume, so tunnels stay and are flagged in QA instead.
    """
    mask, second = largest_component(raw)
    return ndimage.binary_fill_holes(mask), second


def move_edge(mask, step):
    """Robustness study: erodes (step < 0) or dilates (step > 0) the mask by |step| voxels, 6-connected."""
    if not step:
        return mask
    op = ndimage.binary_dilation if step > 0 else ndimage.binary_erosion
    return op(mask, ndimage.generate_binary_structure(3, 1), iterations=abs(step))


def close_mask(mask, spacing, radius_mm):
    """Pre-declared topology contingency (protocol 7.2): 3D closing with a ball of radius_mm, in millimetres."""
    if not radius_mm:
        return mask
    reach = [int(radius_mm // s) for s in spacing]
    axes = np.meshgrid(*[np.arange(-r, r + 1) * s for r, s in zip(reach, spacing)], indexing='ij')
    ball = sum(a ** 2 for a in axes) <= radius_mm ** 2 + 1e-9
    closed = ndimage.binary_closing(np.pad(mask, [(r, r) for r in reach]), structure=ball)  # padding keeps border voxels
    return closed[tuple(slice(r, r + n) for r, n in zip(reach, mask.shape))] | mask


def resample_isotropic(images, mask, spacing, mm=1.0):
    """Trial-leakage sensitivity analysis (protocol 7.5): the phases (trilinear) and the mask (trilinear, kept where
    >= 0.5) sampled every `mm` from the first voxel centre, before meshing."""
    step = mm / np.asarray(spacing, float)
    shape = tuple(int(np.floor((n - 1) / s + 1e-9)) + 1 for n, s in zip(mask.shape, step))

    def sample(volume):
        return ndimage.affine_transform(np.asarray(volume, np.float32), step, output_shape=shape, order=1, mode='nearest')

    return tuple(sample(v) for v in images), sample(mask) >= 0.5, (mm,) * 3


def mask_to_mesh(mask, spacing, pad=2):
    # padding closes the surface where the tumour touches the crop edge
    verts, faces, _, _ = marching_cubes(np.pad(mask.astype(np.float32), pad), level=0.5, spacing=tuple(spacing))
    return verts - pad * np.asarray(spacing, float), faces.astype(np.int64)


def signed_volume(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6)


def surface_area(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def orient_outward(verts, faces):
    """Face winding such that normals point out of the tumour (positive signed volume)."""
    return (verts, faces) if signed_volume(verts, faces) > 0 else (verts, faces[:, ::-1].copy())


def _meshset(verts, faces):
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(verts, np.float64), face_matrix=np.asarray(faces, np.int32)))
    return ms


def clean_mesh(verts, faces, edge_mm=1.0, smooth_steps=10):
    """Repair, close holes, remesh to even ~edge_mm triangles, Taubin smoothing (no shrinkage)."""
    import pymeshlab
    absolute = getattr(pymeshlab, 'AbsoluteValue', None) or getattr(pymeshlab, 'PureValue')
    ms = _meshset(verts, faces)
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes()
    ms.meshing_isotropic_explicit_remeshing(targetlen=absolute(edge_mm), iterations=10)
    if smooth_steps:
        ms.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum=smooth_steps)
    mesh = ms.current_mesh()
    return orient_outward(mesh.vertex_matrix().copy(), mesh.face_matrix().astype(np.int64))


def repair_mesh(verts, faces):
    """The protocol's second repair (7.3) for a cleaned mesh that fails the manifold checks: non-manifold edges and
    vertices, then holes; no remeshing or smoothing, so a mesh that passes is never touched."""
    ms = _meshset(verts, faces)
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes()
    mesh = ms.current_mesh()
    return orient_outward(mesh.vertex_matrix().copy(), mesh.face_matrix().astype(np.int64))


CURVATURE_SCALE_MM = 5.0


def vertex_normals(verts, faces):
    """Area-weighted vertex normals; outward for an outward-wound mesh."""
    face_normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def vertex_curvature(verts, faces, scale_mm=CURVATURE_SCALE_MM):
    """Principal curvatures k1 >= k2 per vertex, positive where an outward mesh is convex.

    Quadric fit z = a x^2 + b xy + c y^2 + d x + e y over all vertices within scale_mm, in each
    vertex's tangent frame. One-ring estimators are too noisy at 1 mm edges, and MeshLab's
    scale-dependent quadric filter crashed the process on real tumour meshes, so this is done here.
    """
    normals = vertex_normals(verts, faces)
    k1, k2 = np.zeros(len(verts)), np.zeros(len(verts))
    for i, nb in enumerate(cKDTree(verts).query_ball_point(verts, r=scale_mm)):
        n = normals[i]
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        d = verts[nb] - verts[i]
        x, y, z = d @ u, d @ v, d @ n
        if len(nb) < 6:
            continue
        a, b, c = np.linalg.lstsq(np.column_stack([x * x, x * y, y * y, x, y]), z, rcond=None)[0][:3]
        # a convex surface bends away from its outward normal (z < 0), hence the minus sign
        k1[i], k2[i] = np.sort(-np.linalg.eigvalsh([[2 * a, b], [b, 2 * c]]))[::-1]
    return k1, k2


def shape_index_curvedness(k1, k2):
    # arctan2 keeps umbilic points (k1 == k2) finite at +-1
    return (2 / np.pi) * np.arctan2(k1 + k2, k1 - k2), np.sqrt((k1 ** 2 + k2 ** 2) / 2)


def mask_at(mask, pts_mm, spacing):
    idx = np.rint(np.asarray(pts_mm) / np.asarray(spacing, float)).astype(int)
    ok = np.all((idx >= 0) & (idx < mask.shape), axis=1)
    out = np.zeros(len(idx), bool)
    out[ok] = mask[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return out


def mesh_qa(verts, faces, mask, spacing, second_ratio):
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
    edges, counts = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    vol_mesh = abs(signed_volume(verts, faces))
    vol_voxel = float(mask.sum() * np.prod(spacing))
    closed = bool((counts == 2).all())  # every edge shared by exactly two faces
    qa = {
        'closed_edge_manifold': closed,
        'vertex_manifold': bool(mesh.is_vertex_manifold()),
        'euler_characteristic': int(len(verts) - len(edges) + len(faces)),
        'vol_mesh_mm3': vol_mesh, 'vol_voxel_mm3': vol_voxel,
        'vol_err_pct': 100 * (vol_mesh - vol_voxel) / vol_voxel,
        'second_component_ratio': second_ratio,
        'n_vertices': len(verts), 'n_faces': len(faces),
    }
    qa['pass_qa'] = qa['closed_edge_manifold'] and qa['vertex_manifold'] and abs(qa['vol_err_pct']) <= 10
    qa['flag_topology'] = qa['euler_characteristic'] != 2
    qa['flag_multifocal'] = second_ratio >= 0.10
    return qa


def shape_features(verts, faces, mask, spacing, k1, k2):
    """IBSI-style morphology from the mesh, axis lengths from voxel PCA, curvature summaries."""
    volume, area = abs(signed_volume(verts, faces)), surface_area(verts, faces)
    hull = ConvexHull(verts)
    eig = np.sort(np.linalg.eigvalsh(np.cov((np.argwhere(mask) * np.asarray(spacing, float)).T)))[::-1]
    si, cv = shape_index_curvedness(k1, k2)
    features = {
        'volume_mm3': volume, 'area_mm2': area, 'surface_to_volume': area / volume,
        'sphericity': (36 * np.pi * volume ** 2) ** (1 / 3) / area,
        'max_diameter_mm': float(pdist(verts[hull.vertices]).max()),
        'major_axis_mm': 4 * np.sqrt(eig[0]), 'minor_axis_mm': 4 * np.sqrt(eig[1]), 'least_axis_mm': 4 * np.sqrt(eig[2]),
        'elongation': np.sqrt(eig[1] / eig[0]), 'flatness': np.sqrt(eig[2] / eig[0]),
        'solidity': volume / hull.volume, 'area_ratio': area / hull.area,
    }
    for name, values in [('shape_index', si), ('curvedness', cv)]:
        features.update({f'{name}_mean': values.mean(), f'{name}_sd': values.std(),
                         f'{name}_p10': np.percentile(values, 10), f'{name}_p90': np.percentile(values, 90)})
    return {k: float(v) for k, v in features.items()}


KINETIC_RANGE = {'washin': (-0.5, 4.0), 'washout': (-0.5, 1.0), 'ser': (0.0, 3.0)}


def denominator_floor(pre, tissue, floor_frac=0.05):
    """v1's enhancement floor: a fraction of the median pre-contrast tissue signal."""
    return max(float(np.median(np.abs(pre[tissue]))) * floor_frac, 1e-3)


def kinetic_maps(pre, early, late, floor_frac=0.05):
    """Scale-invariant wash-in, washout and SER with v1's enhancement floor, clipped to fixed ranges.

    Fixed ranges keep values comparable across patients and trials; per-patient percentile clipping
    rescales each patient differently, and it erased all enhancement in a synthetic crop where the tumour
    was the only enhancing tissue. On five real cases the fixed ranges touch at most 0.1% of tumour voxels.
    """
    tissue = (np.abs(pre) > 1e-6) | (np.abs(early) > 1e-6) | (np.abs(late) > 1e-6)
    floor = denominator_floor(pre, tissue, floor_frac)

    def ratio(num, den):
        return num / np.where(np.abs(den) < floor, np.where(den < 0, -floor, floor), den)

    washin = ratio(early - pre, pre)
    raw = {'washin': washin, 'washout': ratio(late - early, early),
           # SER is undefined without enhancement; 1 is the neutral plateau value
           'ser': np.where(washin < 0.1, 1.0, ratio(early - pre, late - pre))}
    maps = {name: np.where(tissue, np.clip(values, *KINETIC_RANGE[name]), 0).astype(np.float32)
            for name, values in raw.items()}
    return maps, tissue


def surface_points(verts, faces, mask, spacing, n=2048, seed=0):
    import open3d as o3d
    o3d.utility.random.seed(seed)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
    mesh.compute_vertex_normals()
    cloud = mesh.sample_points_poisson_disk(n)
    pts = np.asarray(cloud.points)
    nrm = np.asarray(cloud.normals)
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
    outward = float((~mask_at(mask, pts + nrm, spacing)).mean())
    if outward < 0.5:  # winding came out inverted
        nrm, outward = -nrm, 1 - outward
    return pts, nrm, cKDTree(verts).query(pts)[1], outward


def surface_profiles(maps, mask, pts, nrm, spacing):
    """Kinetics along each normal; inward samples that leave the tumour take the last interior value."""
    spacing = np.asarray(spacing, float)
    values = np.empty((len(pts), len(MAPS), len(OFFSETS_MM)), np.float32)
    for j, d in enumerate(OFFSETS_MM):
        coords = ((pts + d * nrm) / spacing).T
        for i, name in enumerate(MAPS):
            values[:, i, j] = ndimage.map_coordinates(maps[name], coords, order=1, mode='nearest')
    valid_2 = mask_at(mask, pts - 2 * nrm, spacing)
    valid_4 = valid_2 & mask_at(mask, pts - 4 * nrm, spacing)  # once the ray exits, it stays exited
    j0, j2, j4 = OFFSETS_MM.index(0), OFFSETS_MM.index(-2), OFFSETS_MM.index(-4)
    values[~valid_2, :, j2] = values[~valid_2, :, j0]
    values[~valid_4, :, j4] = values[~valid_4, :, j2]
    return values, np.stack([valid_4, valid_2], 1).astype(np.float32)


def point_features(values, flags, si, cv, nrm, pts, centroid):
    return np.concatenate([values.reshape(len(pts), -1), flags, si[:, None], cv[:, None], nrm, pts - centroid], 1)


def region_descriptor(vals, fraction):
    """16 values: fraction, then mean, SD, p10, p50, p90 of each kinetic map."""
    if not len(vals):
        return np.r_[fraction, np.zeros(15)]
    stats = [vals.mean(0), vals.std(0), *np.percentile(vals, [10, 50, 90], axis=0)]
    return np.r_[fraction, np.stack(stats, 1).ravel()]


def voxel_inputs(maps, mask, tissue, spacing, n=4096, seed=0):
    """Method 2 inputs: random tumour voxels for fold-wise k-means, and fixed 3D shell descriptors."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask)
    pick = rng.choice(idx, min(n, len(idx)), replace=False)
    stack = np.stack([maps[m].ravel() for m in MAPS], 1)
    distance = ndimage.distance_transform_edt(~mask, sampling=tuple(spacing)).ravel()
    shells = []
    for lo, hi in SHELLS_MM:
        ring = (distance > lo) & (distance <= hi)
        sel = ring & tissue.ravel()
        shells.append(region_descriptor(stack[sel], sel.sum() / max(ring.sum(), 1)))
    return stack[pick].astype(np.float16), np.stack(shells).astype(np.float32)


# Reference-normalised kinetic maps (trial-leakage sensitivity analysis, protocol 7.5): each map minus its median over
# the crop's non-tumour tissue, over the IQR there (cgmr.build_reference). The stored inputs are linear in the maps, so
# they are transformed exactly.
# Fixed from the label-free reference statistics before any variant input (DECISIONS, 2026-11-29): SER is set to 1
# wherever nothing enhances (its median over all reference voxels is 1 in 98.9% of patients), so its reference is the
# enhancing part; the floor binds for no patient (smallest IQRs 0.16, 0.11 and 0.32).
REFERENCE_COLUMNS = {'washin': 'washin', 'washout': 'washout', 'ser': 'ser_enhancing'}
REFERENCE_SCALE_FLOOR = 0.05


def reference_centre_scale(table):
    """Per patient (rows of kinetic_reference.csv) and map: the centre (median) and the scale (IQR, floored)."""
    columns = [REFERENCE_COLUMNS[m] for m in MAPS]
    centre = table[[f'{c}_median' for c in columns]].to_numpy(float)
    iqr = table[[f'{c}_p75' for c in columns]].to_numpy(float) - table[[f'{c}_p25' for c in columns]].to_numpy(float)
    if not (np.isfinite(centre).all() and np.isfinite(iqr).all()):
        raise ValueError(f'no reference statistics for keys {list(table.index[~np.isfinite(centre + iqr).all(1)])}')
    return centre, np.maximum(iqr, REFERENCE_SCALE_FLOOR)


def normalise_kinetics(values, centre, scale):
    """Kinetic values [..., 3 maps]: each map minus its reference centre, over its reference scale."""
    return (np.asarray(values, np.float32) - centre) / scale


def normalise_shells(shells, centre, scale):
    """Shell descriptors [shells, 16] (fraction, then mean, SD, p10, p50, p90 of each map) as if computed from the
    normalised maps: the location statistics shift and scale, the SD only scales. An empty shell keeps its zeros."""
    out = np.array(shells, np.float32)
    for m in range(len(MAPS)):
        mean, sd, p10, p50, p90 = 1 + 5 * m + np.arange(5)
        out[:, [mean, p10, p50, p90]] = (out[:, [mean, p10, p50, p90]] - centre[m]) / scale[m]
        out[:, sd] /= scale[m]
    empty = np.asarray(shells)[:, 0] == 0
    out[empty] = np.asarray(shells, np.float32)[empty]
    return out


def normalise_profiles(features, centre, scale):
    """Point features [..., 31]: the 21 kinetic samples (map-major) as if sampled from the normalised maps (trilinear
    sampling is linear, so this is exact); the other channels stay."""
    out = np.array(features, np.float32)
    n = len(OFFSETS_MM)
    for m in range(len(MAPS)):
        out[..., m * n:(m + 1) * n] = (out[..., m * n:(m + 1) * n] - centre[m]) / scale[m]
    return out
