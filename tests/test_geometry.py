"""Synthetic shapes with known answers (protocol section 7, QA rule 1)."""
import numpy as np

from cgmr import geometry as g

SPACING = (2.0, 0.7, 0.7)


def voxel_ellipsoid(semi_axes, spacing=SPACING, margin=6.0):
    axes = [np.arange(-(a + margin), a + margin + 1e-9, s) for a, s in zip(semi_axes, spacing)]
    z, y, x = np.meshgrid(*axes, indexing='ij')
    mask = (z / semi_axes[0]) ** 2 + (y / semi_axes[1]) ** 2 + (x / semi_axes[2]) ** 2 <= 1
    return mask


def sphere_mesh(radius=15.0):
    mask = voxel_ellipsoid((radius,) * 3)
    verts, faces = g.clean_mesh(*g.mask_to_mesh(mask, SPACING))
    return mask, verts, faces


def test_sphere_volume_sphericity_curvature():
    radius = 15.0
    mask, verts, faces = sphere_mesh(radius)
    true_volume = 4 / 3 * np.pi * radius ** 3
    volume = abs(g.signed_volume(verts, faces))
    assert abs(volume - true_volume) / true_volume < 0.03
    sphericity = (36 * np.pi * volume ** 2) ** (1 / 3) / g.surface_area(verts, faces)
    assert sphericity > 0.95
    k1, k2 = g.vertex_curvature(verts, faces)
    assert abs(np.median((k1 + k2) / 2) - 1 / radius) / (1 / radius) < 0.10
    shape_index, _ = g.shape_index_curvedness(k1, k2)
    assert np.median(shape_index) > 0.8  # a sphere is a convex cap everywhere


def test_sphere_qa_passes():
    mask, verts, faces = sphere_mesh()
    qa = g.mesh_qa(verts, faces, mask, SPACING, 0.0)
    assert qa['pass_qa'] and qa['euler_characteristic'] == 2


def test_ellipsoid_axes():
    semi = (20.0, 12.0, 8.0)
    mask = voxel_ellipsoid(semi)
    verts, faces = g.clean_mesh(*g.mask_to_mesh(mask, SPACING))
    f = g.shape_features(verts, faces, mask, SPACING, *g.vertex_curvature(verts, faces))
    # voxel PCA of a solid ellipsoid: variance a^2/5, so 4*sqrt(var) = 1.79 a; check ratios instead
    assert abs(f['elongation'] - 12 / 20) < 0.05 and abs(f['flatness'] - 8 / 20) < 0.05
    assert abs(f['max_diameter_mm'] - 40) / 40 < 0.05


def test_profiles_follow_a_radial_pattern():
    radius = 15.0
    mask, verts, faces = sphere_mesh(radius)
    z, y, x = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * s for n, s in zip(mask.shape, SPACING)], indexing='ij')
    distance = np.sqrt(z ** 2 + y ** 2 + x ** 2)
    maps = {m: distance.astype(np.float32) for m in g.MAPS}
    centre = (np.array(mask.shape) - 1) / 2 * np.array(SPACING)
    pts, nrm, _, outward = g.surface_points(verts - centre + centre, faces, mask, SPACING, n=512)
    assert outward > 0.95
    values, flags = g.surface_profiles(maps, mask, pts, nrm, SPACING)
    # distance from the centre grows by ~2 mm per 2 mm step along an outward normal
    steps = np.diff(values[:, 0, :], axis=1).mean(0)
    assert np.allclose(steps, 2.0, atol=0.3)
    assert flags.mean() > 0.95  # a 15 mm sphere is thick enough for -4 mm samples


def test_outer_margin_fills_cavities_and_drops_satellites():
    mask = voxel_ellipsoid((15.0, 15.0, 15.0))
    centre = np.array(mask.shape) // 2
    solid = mask.copy()
    mask[centre[0] - 1:centre[0] + 2, centre[1] - 5:centre[1] + 5, centre[2] - 5:centre[2] + 5] = False  # necrotic core
    mask[0, 0, 0] = True  # satellite voxel
    margin, second = g.outer_margin_mask(mask)
    assert (margin == solid).all() and 0 < second < 0.01


def test_kinetic_maps_keep_a_small_tumour():
    pre = np.full((40, 256, 256), 100, np.float32)
    tumour = np.zeros(pre.shape, bool)
    tumour[18:22, 120:130, 120:130] = True  # 0.015% of the crop
    early, late = pre + 80 * tumour, pre + 60 * tumour
    maps, _ = g.kinetic_maps(pre, early, late)
    assert np.allclose(maps['washin'][tumour], 0.8, atol=1e-5)
    assert np.allclose(maps['washout'][tumour], (160 - 180) / 180, atol=1e-5)
    assert np.allclose(maps['ser'][tumour], 80 / 60, atol=1e-5)
    assert np.allclose(maps['ser'][~tumour], 1.0)  # no enhancement -> neutral SER


def test_inward_flags_on_a_thin_slab():
    mask = np.zeros((10, 80, 80), bool)
    mask[5, 10:70, 10:70] = True  # one 2 mm slice: -4 mm from a flat face always exits
    verts, faces = g.clean_mesh(*g.mask_to_mesh(mask, SPACING))
    pts, nrm, _, _ = g.surface_points(verts, faces, mask, SPACING, n=512)
    maps = {m: np.ones(mask.shape, np.float32) for m in g.MAPS}
    _, flags = g.surface_profiles(maps, mask, pts, nrm, SPACING)
    assert flags[:, 0].mean() < 0.5
    assert (flags[:, 0] <= flags[:, 1]).all()  # once the ray exits, it stays exited


def test_close_mask_fills_a_thin_tunnel():
    mask = voxel_ellipsoid((15.0, 15.0, 15.0))
    centre = np.array(mask.shape) // 2
    mask[:, centre[1], centre[2]] = False  # a 0.7 mm tunnel through every slice: genus 1
    assert g.close_mask(mask, SPACING, 0) is mask
    closed = g.close_mask(mask, SPACING, 2.0)
    assert (closed >= mask).all() and closed[5:-5, centre[1], centre[2]].all()  # the open ends stay as dimples
    assert closed.sum() - mask.sum() < 0.02 * mask.sum()
    verts, faces = g.clean_mesh(*g.mask_to_mesh(closed, SPACING))
    assert g.mesh_qa(verts, faces, closed, SPACING, 0.0)['euler_characteristic'] == 2


def test_second_repair_splits_a_pinched_vertex():
    mask, verts, faces = sphere_mesh(8.0)
    top, bottom = np.argmax(verts[:, 2]), np.argmin(verts[:, 2])
    index = np.arange(len(verts)) + len(verts)
    index[bottom] = top  # a second sphere sitting on the first, sharing one vertex
    pinched = np.vstack([verts, verts + verts[top] - verts[bottom]]), np.vstack([faces, index[faces]])
    assert not g.mesh_qa(*pinched, mask, SPACING, 0.0)['vertex_manifold']
    qa = g.mesh_qa(*g.repair_mesh(*pinched), mask, SPACING, 0.0)
    assert qa['vertex_manifold'] and qa['closed_edge_manifold']
