import importlib.util
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location('gpu_run', Path(__file__).parents[1] / 'kaggle' / 'gpu_run.py')
gpu_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_run)


def test_inputs_are_found_whether_kaggle_unpacked_them_or_not(tmp_path):
    root = tmp_path / 'input'
    (root / 'cgmrnet-v2-tensors').mkdir(parents=True)
    with zipfile.ZipFile(root / 'cgmrnet-v2-tensors' / 'bundle.zip', 'w') as z:  # kept zipped: extracted to tmp
        z.writestr('MANIFEST.json', '{}')
        z.writestr('tables/cohort.csv', 'pid\n')
    bundle = gpu_run.unpacked(root, 'bundle.zip', 'MANIFEST.json', tmp_path / 'tmp')
    assert (bundle / 'tables' / 'cohort.csv').exists()
    crops = root / 'cgmrnet-v2-features-crops' / 'crops' / 'mamamia-expert'  # already unpacked: used in place
    crops.mkdir(parents=True)
    (crops / '7.npz').write_bytes(b'')
    assert gpu_run.unpacked(root, 'crops.zip', 'crops/*/*.npz', tmp_path / 'tmp2') == crops


def test_geometry_missing_from_the_bundle_comes_from_an_attached_kernel_output(tmp_path):
    root, name = tmp_path / 'input', 'mamamia-expert_remesh07_close2'
    (root / 'cgmrnet-v2-features-s6-remesh07').mkdir(parents=True)
    with zipfile.ZipFile(root / 'cgmrnet-v2-features-s6-remesh07' / 's6_remesh07.zip', 'w') as z:
        for member in ('surface_profiles/7.npz', 'mesh_qa.csv', 'meshes/k7.ply', 'habitat_inputs/7.npz'):
            z.writestr(f'geometry/{name}/{member}', 'x')
    tables = root / 'cgmrnet-v2-features-s6-remesh07' / 'tables' / 'geometry' / name  # features_run's copy, outside the zip
    tables.mkdir(parents=True)
    (tables / 'mesh_qa.csv').write_text('x')
    folder = gpu_run.attached_geometry(name, tmp_path / 'tmp', root)
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()) == \
        ['mesh_qa.csv', 'surface_profiles/7.npz']  # only what Method 4 reads
    unpacked = root / 's6' / 'geometry' / name  # if Kaggle unpacks the zip (short path: Windows' 260-character limit)
    (unpacked / 'surface_profiles').mkdir(parents=True)
    assert gpu_run.attached_geometry(name, tmp_path / 'tmp3', root) == unpacked
    try:
        gpu_run.attached_geometry('mamamia-expert_smooth30_close2', tmp_path / 'tmp', root)
        raise AssertionError('a geometry in no input was found')
    except FileNotFoundError:
        pass
