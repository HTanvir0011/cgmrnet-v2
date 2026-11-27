from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

torch = pytest.importorskip('torch')

from cgmr import build_bundle, build_crops, fusion  # noqa: E402
from cgmr.b1_clinical import run as b1_run  # noqa: E402
from cgmr.b6_resnet3d import ResNet10  # noqa: E402


def test_slices_are_the_largest_and_repeat_when_too_few():
    mask = np.zeros((10, 32, 32), bool)
    mask[4, 8:24, 8:24] = True  # the largest tumour slice
    mask[5, 10:22, 10:22] = True  # the only other slice with tumour
    scaled = np.broadcast_to((np.arange(10) / 10)[None, :, None, None], (3, 10, 32, 32)).astype(np.float32)
    slices = build_crops.largest_slices(scaled, mask)
    assert slices.shape == (3, 3, 224, 224) and slices.dtype == np.uint8
    assert list(slices[:, 0, 100, 100]) == [102, 128, 102]  # slices 4, 5, then 4 again


def test_cube_is_centred_on_the_tumour_in_millimetres():
    mask = np.zeros((40, 200, 200), bool)
    mask[18:22, 60:80, 120:140] = True  # 8 x 10 x 10 mm at spacing (2, 0.5, 0.5)
    scaled = np.zeros((3, 40, 200, 200), np.float32)
    scaled[:, mask] = 1.0
    cube = build_crops.tumour_cube(scaled, mask, (2.0, 0.5, 0.5))
    assert cube.shape == (3, 64, 64, 64) and cube.dtype == np.float16
    bright = cube[0].astype(float) > 0.5
    np.testing.assert_allclose(ndimage.center_of_mass(bright), 31.5, atol=0.6)
    extent = [bright.any(axis=tuple(a for a in range(3) if a != k)).sum() for k in range(3)]
    assert abs(extent[0] - 8) <= 1 and abs(extent[1] - 10) <= 1 and abs(extent[2] - 10) <= 1


def test_resnet10_gives_one_score_per_cube():
    with torch.no_grad():
        assert ResNet10(0.0, width=8).eval()(torch.randn(2, 3, 64, 64, 64), None).shape == (2,)
    assert sum(p.numel() for p in ResNet10(0.0).parameters()) > 1e7  # standard 64-512 widths


def test_slice_vit_averages_slice_logits():
    transformers = pytest.importorskip('transformers')
    from cgmr.b5_vit import SliceViT
    config = transformers.ViTConfig(image_size=32, patch_size=16, hidden_size=32, num_hidden_layers=1,
                                    num_attention_heads=2, intermediate_size=64, num_labels=1)
    model = SliceViT(config).eval()
    x = torch.randn(2, 3, 3, 32, 32)
    with torch.no_grad():
        per_slice = model.vit(pixel_values=x.flatten(0, 1)).logits.view(2, 3)
        assert torch.allclose(model(x, None), per_slice.mean(1), atol=1e-6)


class LinearEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 1)

    def forward(self, x, code):
        return self.linear(x).squeeze(-1)

    def embed(self, x, code):
        return x[:, :2]


class ZeroInputs:
    """An image-only method whose inputs are all zero, so its score cannot differ between patients."""
    name, residual = 'T', False
    defaults = {'lr': 1e-2, 'epochs': 2, 'patience': 5}

    def __init__(self, n):
        self.x = torch.zeros(n, 4)

    def prepare(self, train, cfg, seed, device):
        return SimpleNamespace(batch=lambda idx: self.x[idx], views=lambda idx: [self.x[idx]])

    def encoder(self, cfg):
        return LinearEncoder()


def test_image_only_models_ignore_b1_but_keep_it_as_the_reference(cohort_and_folds):
    cohort, folds = cohort_and_folds
    predictions, _, _ = fusion.run_nested(ZeroInputs(len(cohort)), cohort, folds, 'primary', {'lam0': {'lam': 0.0}},
                                          'cpu', log=lambda *_: None)
    assert (predictions.groupby('outer').p.nunique() == 1).all()  # no clinical offset in the score
    b1, _ = b1_run(cohort, folds, 'primary')
    merged = predictions.merge(b1[['pid', 'p']], on='pid', suffixes=('', '_b1_file'))
    np.testing.assert_allclose(merged.p_b1, merged.p_b1_file, atol=1e-6)


def test_outer_splits_run_apart_merge_into_one_run_with_embeddings(tmp_path, cohort_and_folds):
    import pandas as pd
    from cgmr.common import save_json
    cohort, folds = cohort_and_folds
    method, grid, quiet = ZeroInputs(len(cohort)), {'lam0': {'lam': 0.0}}, (lambda *_: None)
    whole = fusion.run_nested(method, cohort, folds, 'primary', grid, 'cpu', log=quiet)
    run = tmp_path / 'T' / 'primary'
    for outers in (['0', '1', '2'], ['3', '4']):  # one part per GPU
        rows, part = [], run / f"part-{'-'.join(outers)}"
        predictions, inner, selection = fusion.run_nested(method, cohort, folds, 'primary', grid, 'cpu', log=quiet,
                                                          outers=outers, embeddings=rows)
        part.mkdir(parents=True)
        save_json(part / 'config.json', {'model': 'T', 'variant': None, 'analysis': 'primary', 'grid': grid,
                                         'geometry': 'g', 'patients': len(cohort), 'all_outers': list('01234'),
                                         'code_sha256': 'c', 'protocol_sha256': 'p', 'outers': outers,
                                         'device': 'cpu', 'started': 't'})
        predictions.to_csv(part / 'predictions.csv', index=False)
        inner.to_csv(part / 'inner_predictions.csv', index=False)
        save_json(part / 'selection.json', selection)
        fusion.save_embeddings(part / 'embeddings.npz', rows)
    (run / 'part-3-4').rename(tmp_path / 'aside')
    with pytest.raises(ValueError):  # outer splits 3 and 4 missing
        fusion.merge_parts(run)
    (tmp_path / 'aside').rename(run / 'part-3-4')
    fusion.merge_parts(run)
    for name, frame in (('predictions.csv', whole[0]), ('inner_predictions.csv', whole[1])):
        pd.testing.assert_frame_equal(pd.read_csv(run / name), frame.reset_index(drop=True), check_dtype=False)
    with np.load(run / 'embeddings.npz') as z:  # each of the 20 fits embeds its validation and test patients
        assert z['z'].shape == (8 * len(cohort), 2) and set(z['part']) == {'val', 'test'} and set(z['outer']) == set('01234')
    with pytest.raises(FileExistsError):
        fusion.merge_parts(run)


def test_bundle_holds_keys_not_patient_ids(tmp_path, cohort_and_folds):
    cohort, folds = cohort_and_folds
    (tmp_path / 'root' / 'tables').mkdir(parents=True)
    cohort.to_csv(tmp_path / 'root' / 'tables' / 'cohort.csv', index=False)
    folds.to_csv(tmp_path / 'root' / 'tables' / 'folds.csv', index=False)
    profiles, crops = tmp_path / 'geo' / 'surface_profiles', tmp_path / 'crops'
    profiles.mkdir(parents=True)
    crops.mkdir()
    for k in cohort.key[:3]:
        np.savez(profiles / f'{k}.npz', features=np.zeros((2, 2)))
        np.savez(crops / f'{k}.npz', cube=np.zeros(1))
    bundle = tmp_path / 'bundle'
    manifest = build_bundle.build(tmp_path / 'root', tmp_path / 'geo', crops, bundle)
    tables = (bundle / 'tables' / 'cohort.csv').read_text() + (bundle / 'tables' / 'folds.csv').read_text()
    assert not any(pid in tables for pid in cohort.pid)
    assert manifest['files'] == {'geometry/surface_profiles': 3, 'image_crops': 3}
    assert (bundle / 'cgmr' / 'fusion.py').exists() and (bundle / 'protocol' / 'PROTOCOL.md').exists()
    with pytest.raises(FileExistsError):
        build_bundle.build(tmp_path / 'root', tmp_path / 'geo', crops, bundle)
    tables_only = build_bundle.build(tmp_path / 'root', None, None, tmp_path / 'tables_only')
    assert tables_only['files'] == {} and (tmp_path / 'tables_only' / 'tables' / 'folds.csv').exists()
    import pandas as pd
    run = tmp_path / 'run'  # a run made on Kaggle carries the bundle's pseudonyms
    run.mkdir()
    pd.read_csv(bundle / 'tables' / 'cohort.csv')[['pid', 'key']].assign(p=0.5).to_csv(run / 'predictions.csv', index=False)
    build_bundle.restore(run, tmp_path / 'root')
    back = pd.read_csv(run / 'predictions.csv').merge(cohort[['pid', 'key']], on='key', suffixes=('', '_real'))
    assert len(back) == len(cohort) and (back.pid == back.pid_real).all()
    with pytest.raises(ValueError):  # applying it twice is refused
        build_bundle.restore(run, tmp_path / 'root')


def test_input_ablations_leave_out_patients_whose_automatic_mask_failed(tmp_path):
    import pandas as pd
    cohort = pd.DataFrame({'key': [1, 2, 3, 4], 'pid': list('abcd')})
    folds = pd.DataFrame({'pid': list('abcd'), 'fold': [0, 1, 0, 1]})
    pd.DataFrame({'key': [1, 2, 3, 4], 'error': ['', 'ValueError: empty mask', None, '']}).to_csv(
        tmp_path / 'mesh_qa.csv', index=False)
    kept, kept_folds, left_out = fusion.without_inputs(cohort, folds, tmp_path)
    assert left_out == [2] and kept.key.tolist() == [1, 3, 4] and kept_folds.pid.tolist() == ['a', 'c', 'd']
