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
