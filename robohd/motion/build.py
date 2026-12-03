"""Build the scene motions and the motion library from your own BONES-SEED download.

    python -m robohd.motion.build [--bones DIR] [--scenes NAME ...] [--jobs N] [--check]

Reads the SOMA Uniform clips the recipes name (``<bones>/soma_uniform/bvh/<date>/<clip>.bvh``; when they are not
extracted, the ones needed are taken from ``soma_uniform.tar.gz`` in ``<bones>`` or ``<bones>/archives``), the base
skeleton ``<bones>/soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh`` and the avatar's ``rig.npz``
(``python -m robohd.motion.avatar``); checks every clip against the sha256 and the avatar against the fingerprints in
``recipes/manifest.json``; writes ``<data>/motions/<scene>.npz`` and ``<data>/motion_library``. ``--check`` compares
the built files with the fingerprints in the manifest."""
import argparse
import hashlib
import json
import multiprocessing
import tarfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import bvh, library, recipe, retarget, store

HERE = Path(__file__).resolve().parent
RECIPES = HERE / 'recipes'
LABELS = 'metadata/seed_metadata_v002_temporal_labels.jsonl'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(array):
    """Four weighted sums of an array: compares built data across machines without carrying the data."""
    a = np.asarray(array, float).ravel(); k = np.arange(a.size)
    return [float(a @ np.cos(k * .6180339887 * (i + 1))) for i in range(4)]


def same(a, b):
    return np.allclose(a, b, rtol=1e-6, atol=1e-4)


def rig_matches(manifest):
    """Whether the avatar in place is the one the recipes were made with."""
    path = store.avatar_dir() / 'rig.npz'
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as rig:
        return all(same(fingerprint(rig[k]), manifest['avatar'][k]) for k in ('bind', 'vertices', 'weights'))


def extract(bones, members):
    """Take the given clips out of the SOMA Uniform archive in one pass."""
    archive = next((p for p in (bones / 'soma_uniform.tar.gz', bones / 'archives/soma_uniform.tar.gz') if p.exists()), None)
    if archive is None:
        return members
    want = set(members)
    print(f'extracting {len(want)} clips from {archive} (one pass over the archive)', flush=True)
    with tarfile.open(archive, 'r|gz') as t:
        for member in t:
            if member.name in want:
                t.extract(member, bones, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {})); want.discard(member.name)
                if not want: break
    return sorted(want)


def check_inputs(bones, manifest, clips):
    missing = [c for c in clips if not (bones / c).exists()]
    if missing:
        missing = extract(bones, missing)
    if missing:
        raise SystemExit(f'{len(missing)} BONES-SEED clips are missing under {bones}, e.g. {missing[:3]}')
    files = {c: bones / c for c in clips} | {retarget.REST_BVH: bones / retarget.REST_BVH}
    bad = [name for name, path in files.items() if not path.exists() or sha256(path) != manifest['inputs'][name]]
    if bad:
        raise SystemExit(f'{len(bad)} inputs differ from the ones the recipes were made with: {bad[:5]}')
    if not rig_matches(manifest):
        raise SystemExit(f'{store.avatar_dir() / "rig.npz"} is missing or not the avatar the recipes were made with: build it with `python -m robohd.motion.avatar`')


_rt = None


def _retargeter(bones):
    global _rt
    if _rt is None:
        _rt = retarget.Retargeter(retarget.load_rig(store.avatar_dir()), bones / retarget.REST_BVH)
    return _rt


def build_scene(args):
    name, bones, out = args
    rt = _retargeter(bones)
    clips = {}

    def sample(path, times):
        if path not in clips:
            clips.clear(); clips[path] = bvh.Clip(bones / path)
        return rt.poses(clips[path], times)

    with np.load(RECIPES / f'{name}.npz', allow_pickle=False) as z:
        r = {k: z[k] for k in z.files}
    T = recipe.evaluate(r, sample, rt.parents)
    data = {'transforms': T, 'names': np.array(rt.names), 'parents': rt.parents, 'fps': r['fps']}
    if 'baked_fps' in r:  # props follow a joint of the trajectory-level frames (-1: the world)
        F = recipe.evaluate(r, sample, rt.parents, upto=2)
        rel = np.tile(np.eye(4), r['baked_rel_pos'].shape[:2] + (1, 1))
        rel[..., :3, :3] = Rotation.from_quat(r['baked_rel_quat'].reshape(-1, 4).astype(float)).as_matrix().reshape(rel.shape[:2] + (3, 3))
        rel[..., :3, 3] = r['baked_rel_pos']
        follow = np.stack([F[:len(rel), j] if j >= 0 else np.tile(np.eye(4), (len(rel), 1, 1)) for j in r['baked_joint']], axis=1)
        world = follow @ rel
        data.update(baked_fps=r['baked_fps'], baked_prop_names=r['baked_prop_names'], baked_prop_pos=world[..., :3, 3],
                    baked_prop_quat=Rotation.from_matrix(world[..., :3, :3].reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(world.shape[:2] + (4,)),
                    baked_door_joints=r['baked_door_joints'], baked_door_qpos=r['baked_door_qpos'])
    np.savez_compressed(out / f'{name}.npz', **data)
    return name


def build_library(bones, manifest, out):
    rt = _retargeter(bones)
    rows = [{k: v for k, v in r.items() if k != 'fingerprint'} for r in manifest['library']]
    takes = {}
    for r in rows:
        take = library.import_take(rt, bvh.Clip(bones / r['archive_path']))
        (out / 'takes' / r['filename']).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'takes' / r['filename'] / 'trajectory.npz', **take)
        takes[r['filename']] = take
    labels = library.temporal_labels(bones / LABELS, {r['filename'] for r in rows})
    if not labels:
        print(f'note: {bones / LABELS} not found; the index has no temporal labels')
    library.write_index(out, rows, takes, labels)


def check(manifest, scenes):
    bad = []
    for name in scenes:
        path = store.motions_dir() / f'{name}.npz'
        if not path.exists() or not same(fingerprint(np.load(path)['transforms']), manifest['scenes'][name]):
            bad.append(name)
    for r in manifest['library']:
        path = store.library_dir() / 'takes' / r['filename'] / 'trajectory.npz'
        if not path.exists() or not same(fingerprint(np.load(path)['transforms']), r['fingerprint']):
            bad.append(r['filename'])
    print(f'{len(scenes) + len(manifest["library"]) - len(bad)} of {len(scenes) + len(manifest["library"])} built files match' + (f'; differ or missing: {bad}' if bad else ''))
    return not bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bones', type=Path, default=None, help='BONES-SEED root (default: <data>/bones_seed)')
    p.add_argument('--scenes', nargs='*', help='scene names (default: all)')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--no-library', action='store_true')
    p.add_argument('--check', action='store_true', help='only compare built files with the manifest')
    a = p.parse_args(argv)
    manifest = json.loads((RECIPES / 'manifest.json').read_text())
    scenes = a.scenes or sorted(manifest['scenes'])
    unknown = sorted(set(scenes) - set(manifest['scenes']))
    if unknown:
        raise SystemExit(f'unknown scenes: {unknown}')
    if a.check:
        raise SystemExit(0 if check(manifest, scenes) else 1)
    bones = (a.bones or store.bones_dir()).resolve()
    clips = sorted({c for s in scenes for c in manifest['scene_clips'][s]} | (set() if a.no_library else {r['archive_path'] for r in manifest['library']}))
    check_inputs(bones, manifest, clips)
    start = time.time()
    store.motions_dir().mkdir(parents=True, exist_ok=True)
    with multiprocessing.Pool(a.jobs) as pool:
        for k, name in enumerate(pool.imap_unordered(build_scene, [(s, bones, store.motions_dir()) for s in scenes]), 1):
            print(f'[{k}/{len(scenes)}] {name}', flush=True)
    if not a.no_library:
        build_library(bones, manifest, store.library_dir())
        print(f'motion library: {len(manifest["library"])} takes -> {store.library_dir()}')
    print(f'built in {time.time() - start:.0f} s')
    check(manifest, scenes)


if __name__ == '__main__':
    main()
