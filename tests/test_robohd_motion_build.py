import io
import json
import tarfile

import numpy as np

from robohd.motion import build

MANIFEST = build.RECIPES / 'manifest.json'


def test_fingerprint_tolerates_noise_only():
    a = np.random.default_rng(0).normal(size=(40, 55, 4, 4))
    assert build.same(build.fingerprint(a), build.fingerprint(a + 1e-12))
    b = a.copy(); b[3, 7, 0, 3] += 1e-2
    assert not build.same(build.fingerprint(a), build.fingerprint(b))


def test_recipes_match_manifest():
    m = json.loads(MANIFEST.read_text())
    assert len(m['scenes']) == 168 and len(m['library']) == 81
    for name in m['scenes']:
        with np.load(build.RECIPES / f'{name}.npz') as r:
            clips = r['clips'].tolist()
            assert clips == m['scene_clips'][name]
            assert int(r['sample_clip'].max()) < len(clips) and int(r['fps']) == 20
    for c in set().union(*m['scene_clips'].values()) | {r['archive_path'] for r in m['library']}:
        assert c.startswith('soma_uniform/bvh/') and c.endswith('.bvh') and len(m['inputs'][c]) == 64


def test_scene_list_matches_benchmark():
    from pathlib import Path
    scenes = Path(build.HERE).parents[0] / 'scenes'
    names = {p.stem for p in scenes.glob('*.json')}
    if names:
        assert names == set(json.loads(MANIFEST.read_text())['scenes'])


def test_extract_takes_only_the_listed_clips(tmp_path):
    (tmp_path / 'archives').mkdir()
    with tarfile.open(tmp_path / 'archives/soma_uniform.tar.gz', 'w:gz') as t:
        for name in ('soma_uniform/bvh/1/a.bvh', 'soma_uniform/bvh/1/b c.bvh', 'soma_uniform/bvh/2/d.bvh'):
            info = tarfile.TarInfo(name); data = name.encode(); info.size = len(data); t.addfile(info, io.BytesIO(data))
    left = build.extract(tmp_path, ['soma_uniform/bvh/1/b c.bvh', 'soma_uniform/bvh/2/d.bvh', 'soma_uniform/bvh/9/x.bvh'])
    assert left == ['soma_uniform/bvh/9/x.bvh']
    assert (tmp_path / 'soma_uniform/bvh/1/b c.bvh').exists() and not (tmp_path / 'soma_uniform/bvh/1/a.bvh').exists()
