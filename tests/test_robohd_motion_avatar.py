import json
import struct

import numpy as np
import pytest

from robohd.motion import avatar, build

MANIFEST = json.loads((build.RECIPES / 'manifest.json').read_text())


def glb(path, names, at, vertices, joints, weights, faces):
    """A skinned mesh on unparented joints at ``at``, one untextured material."""
    blobs, views, accessors = [], [], []

    def add(array, kind, component):
        data = np.ascontiguousarray(array).tobytes(); offset = sum(len(b) for b in blobs)
        blobs.append(data + b'\0' * (-len(data) % 4))
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
        accessors.append({'bufferView': len(views) - 1, 'componentType': component, 'count': len(array), 'type': kind})
        return len(accessors) - 1
    inverse = np.tile(np.eye(4, dtype='<f4'), (len(names), 1, 1)); inverse[:, :3, 3] = -np.asarray(at)
    attributes = {'POSITION': add(np.asarray(vertices, '<f4'), 'VEC3', 5126), 'JOINTS_0': add(np.asarray(joints, 'u1'), 'VEC4', 5121),
                  'WEIGHTS_0': add(np.asarray(weights, '<f4'), 'VEC4', 5126), 'TEXCOORD_0': add(np.full((len(vertices), 2), .5, '<f4'), 'VEC2', 5126)}
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': list(range(len(names) + 1))}],
           'nodes': [{'name': n, 'translation': list(map(float, p))} for n, p in zip(names, at)] + [{'name': 'body', 'mesh': 0, 'skin': 0}],
           'skins': [{'joints': list(range(len(names))), 'inverseBindMatrices': add(inverse.transpose(0, 2, 1).reshape(-1, 16), 'MAT4', 5126)}],
           'materials': [{'name': 'cloth', 'pbrMetallicRoughness': {'baseColorFactor': [1, 0, 0, 1]}}],
           'meshes': [{'primitives': [{'attributes': attributes, 'indices': add(np.asarray(faces, '<u2').ravel(), 'SCALAR', 5123), 'material': 0}]}],
           'accessors': accessors, 'bufferViews': views, 'buffers': [{'byteLength': sum(len(b) for b in blobs)}]}
    text = json.dumps(doc).encode(); text += b' ' * (-len(text) % 4); binary = b''.join(blobs)
    path.write_bytes(struct.pack('<III', 0x46546C67, 2, 28 + len(text) + len(binary)) + struct.pack('<II', len(text), 0x4E4F534A) + text
                     + struct.pack('<II', len(binary), 0x004E4942) + binary)


def test_skeleton_is_a_tree_the_model_joints_map_into():
    assert len(avatar.NAMES) == len(set(avatar.NAMES)) == len(avatar.PARENTS) == 55
    assert all(p < i for i, p in enumerate(avatar.PARENTS)) and avatar.PARENTS.count(-1) == 1
    for child, parent in (('left_knee', 'left_hip'), ('right_foot', 'right_ankle'), ('head', 'neck'), ('jaw', 'head'), ('left_collar', 'spine3'),
                          ('right_collar', 'spine3'), ('right_wrist', 'right_elbow'), ('right_thumb1', 'right_wrist'), ('left_ring3', 'left_ring2')):
        assert avatar.NAMES[avatar.PARENTS[avatar.NAMES.index(child)]] == parent
    assert set(avatar.SOURCE.values()) == set(avatar.NAMES) - {'jaw'}
    assert set(MANIFEST['avatar']) == {'glb', 'bind', 'vertices', 'weights'} and 'rig.npz' not in MANIFEST['inputs']


def test_convert_merges_joints_and_keeps_the_bind_pose(tmp_path):
    names = sorted(avatar.SOURCE); at = np.random.default_rng(0).uniform(-.5, .5, (len(names), 3))
    hand, twist, tip = (names.index(n) for n in ('LeftHand', 'LeftForeArm1', 'LeftHandIndex4'))
    vertices = [[0, 0, 0], [.2, 0, 1.7], [0, .1, 1.7]]
    glb(tmp_path / 'person.glb', names, at, vertices, [[hand, twist, 0, 0], [twist, tip, 0, 0], [tip, 0, 0, 0]],
        [[.5, .5, 0, 0], [.25, .75, 0, 0], [1, 0, 0, 0]], [[0, 1, 2]])
    avatar.convert(tmp_path / 'person.glb', tmp_path / 'out')
    with np.load(tmp_path / 'out/rig.npz') as rig:
        rig = {k: rig[k] for k in rig.files}
    assert rig['names'].tolist() == avatar.NAMES and rig['parents'].tolist() == avatar.PARENTS
    wrist, elbow, index3, head, jaw = (avatar.NAMES.index(n) for n in ('left_wrist', 'left_elbow', 'left_index3', 'head', 'jaw'))
    assert np.allclose(rig['vertices'], [[0, 0, 0], [.2, 1.7, 0], [0, 1.7, -.1]], atol=1e-6)        # the skin is Y-up
    assert np.allclose(rig['weights'][:, [wrist, elbow, index3]], [[.5, .5, 0], [0, .25, .75], [0, 0, 1]]) and np.allclose(rig['weights'].sum(axis=1), 1)
    x, y, z = at[names.index('Head')]
    assert np.allclose(rig['bind'][head, :3, 3], [x, z, -y], atol=1e-6) and np.allclose(rig['bind'][jaw, :3, 3] - rig['bind'][head, :3, 3], avatar.JAW)
    assert np.allclose(rig['bind'][elbow, :3, 3], at[names.index('LeftForeArm')][[0, 2, 1]] * [1, 1, -1], atol=1e-6)   # not a twist joint's place
    from PIL import Image
    atlas = np.asarray(Image.open(tmp_path / 'out/albedo.png'))
    assert atlas.shape == (avatar.TILE + 2 * avatar.PAD,) * 2 + (4,) and (atlas[avatar.PAD:-avatar.PAD] == [255, 0, 0, 255]).all()   # the factor's colour, edges padded
    mujoco = pytest.importorskip('mujoco')
    model = mujoco.MjModel.from_xml_path(str(tmp_path / 'out/human.xml'))
    assert (model.nskin, model.nmocap, model.skin_vertnum[0], model.skin_facenum[0]) == (1, 55, 3, 1)


def test_convert_refuses_a_posed_model(tmp_path):
    names = sorted(avatar.SOURCE); at = np.zeros((len(names), 3)); at[:, 2] = np.linspace(0, 1.7, len(names))
    glb(tmp_path / 'person.glb', names, at, [[0, 0, 0], [0, 0, 1.7], [0, .1, 1.7]], [[0, 0, 0, 0]] * 3, [[1, 0, 0, 0]] * 3, [[0, 1, 2]])
    raw = bytearray((tmp_path / 'person.glb').read_bytes()); doc_len = struct.unpack_from('<I', raw, 12)[0]
    doc = json.loads(raw[20:20 + doc_len]); doc['nodes'][5]['translation'] = [1., 0., 0.]
    text = json.dumps(doc).encode(); text += b' ' * (-len(text) % 4); rest = bytes(raw[20 + doc_len:])
    (tmp_path / 'posed.glb').write_bytes(struct.pack('<III', 0x46546C67, 2, 20 + len(text) + len(rest)) + struct.pack('<II', len(text), 0x4E4F534A) + text + rest)
    with pytest.raises(ValueError, match='bind pose'):
        avatar.convert(tmp_path / 'posed.glb', tmp_path / 'out')


def test_rig_check_tells_the_avatar_from_another(tmp_path, monkeypatch):
    monkeypatch.setenv('ROBOHD_DATA', str(tmp_path))
    assert not build.rig_matches(MANIFEST)
    (tmp_path / 'avatar').mkdir()
    np.savez(tmp_path / 'avatar/rig.npz', bind=np.tile(np.eye(4), (55, 1, 1)), vertices=np.ones((10, 3)), weights=np.ones((10, 55), np.float32))
    assert not build.rig_matches(MANIFEST)
