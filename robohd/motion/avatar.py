"""Build the person's avatar from the Virtual Community asset set.

    python -m robohd.motion.avatar [--glb FILE]

Takes ``avatars/models/custom_Naomi_Zhang.glb`` of https://huggingface.co/datasets/Virtual-Community-AI/assets
(downloaded into ``<data>/avatar`` when ``--glb`` is not given) and checks it against the sha256 in
``recipes/manifest.json``. Writes ``<data>/avatar``: ``human.xml``, a MuJoCo skin on 55 mocap bodies; ``albedo.png``,
the base-colour textures in one atlas; ``rig.npz``, the bind pose, the vertices and their weights. The model's 73
joints are merged into the 55 controls of ``skeleton.json``: twist, end and extra neck joints go to the control they
hang from. The skin is drawn only, it has no collision geometry."""
import argparse
import io
import json
import struct
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import build, store

NAME = 'custom_Naomi_Zhang'
URL = f'https://huggingface.co/datasets/Virtual-Community-AI/assets/resolve/main/avatars/models/{NAME}.glb'
FILES = ('human.xml', 'albedo.png', 'rig.npz')
SKELETON = json.loads((Path(__file__).resolve().parent / 'skeleton.json').read_text())   # the 55 controls of the motions
NAMES, PARENTS, JAW = SKELETON['names'], SKELETON['parents'], SKELETON['jaw_under_head']
TO_SKIN = np.array([[1., 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
TILE, PAD = 1024, 2

SOURCE = {'Hips': 'pelvis', 'Spine': 'spine1', 'Spine1': 'spine2', 'Spine2': 'spine3', 'Neck': 'neck', 'Neck1': 'neck',
          'Neck2': 'neck', 'Head': 'head', 'HeadTop_End': 'head', 'LeftEye': 'left_eye_smplhf', 'RightEye': 'right_eye_smplhf'}
for _side in ('Left', 'Right'):
    _s = _side.lower()
    SOURCE.update({_side + a: f'{_s}_{b}' for a, b in (
        ('Shoulder', 'collar'), ('Arm', 'shoulder'), ('ForeArm', 'elbow'), ('ForeArm1', 'elbow'), ('ForeArm2', 'elbow'),
        ('Hand', 'wrist'), ('UpLeg', 'hip'), ('Leg', 'knee'), ('Foot', 'ankle'), ('ToeBase', 'foot'), ('Toe_End', 'foot'))})
    SOURCE.update({f'{_side}Hand{f}{i}': f'{_s}_{f.lower()}{min(i, 3)}' for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky') for i in (1, 2, 3, 4)})


def read_glb(path):
    """The JSON document of a GLB 2.0 file, its binary chunk and a reader of its accessors."""
    raw = Path(path).read_bytes()
    magic, version, length = struct.unpack_from('<III', raw)
    if magic != 0x46546C67 or version != 2 or length != len(raw):
        raise ValueError(f'{path} is not a complete GLB 2.0 file')
    chunks, offset = {}, 12
    while offset < length:
        size, kind = struct.unpack_from('<II', raw, offset)
        chunks[kind] = raw[offset + 8:offset + 8 + size]; offset += 8 + size
    doc, binary = json.loads(chunks[0x4E4F534A]), chunks[0x004E4942]

    def accessor(index):
        a = doc['accessors'][index]; view = doc['bufferViews'][a['bufferView']]
        if a.get('sparse') or a.get('normalized') or view['buffer'] != 0:
            raise ValueError('Expected dense, unnormalized accessors in the embedded buffer')
        dtype = np.dtype({5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']])
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
        values = np.ndarray((a['count'], width), dtype=dtype, buffer=binary, offset=view.get('byteOffset', 0) + a.get('byteOffset', 0),
                            strides=(view.get('byteStride', dtype.itemsize * width), dtype.itemsize)).copy()
        return values.reshape(-1, 4, 4).transpose(0, 2, 1) if a['type'] == 'MAT4' else values  # glTF is column major
    return doc, binary, accessor


def _quat_matrix(q):
    x, y, z, w = (float(v) for v in q); s = 2 / (x * x + y * y + z * z + w * w)
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def global_frames(doc):
    """World transform of every node of the scene."""
    out = {}

    def visit(i, parent):
        n = doc['nodes'][i]
        if 'matrix' in n:
            m = np.array(n['matrix'], float).reshape(4, 4).T
        else:
            m = np.eye(4); m[:3, :3] = _quat_matrix(n.get('rotation', [0, 0, 0, 1])) @ np.diag(n.get('scale', [1, 1, 1])); m[:3, 3] = n.get('translation', [0, 0, 0])
        out[i] = parent @ m
        for c in n.get('children', []):
            visit(c, out[i])
    for i in doc['scenes'][doc.get('scene', 0)]['nodes']:
        visit(i, np.eye(4))
    return out


def merge_weights(joints, weights, controls, count):
    """Skin weights per control: each vertex's weights on the source joints, added up on the control they map to."""
    total = weights.sum(axis=1)
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(total <= 0) or np.max(np.abs(total - 1)) > .01:
        raise ValueError('Invalid skin weights')
    merged = np.zeros((len(joints), count), dtype=np.float32)
    for col in range(joints.shape[1]):
        np.add.at(merged, (np.arange(len(joints)), controls[joints[:, col]]), weights[:, col] / total)
    return merged


def tile(doc, binary, index):
    """One material's base colour as an opaque RGBA tile."""
    material = doc['materials'][index]; pbr = material.get('pbrMetallicRoughness', {})
    factor = np.array(pbr.get('baseColorFactor', [1, 1, 1, 1]), float); texture = pbr.get('baseColorTexture')
    if material.get('alphaMode', 'OPAQUE') != 'OPAQUE' or (texture and (texture.get('texCoord', 0) != 0 or texture.get('extensions'))):
        raise ValueError('Expected opaque materials on the first UV set')
    if texture:
        view = doc['bufferViews'][doc['images'][doc['textures'][texture['index']]['source']]['bufferView']]; start = view.get('byteOffset', 0)
        im = Image.open(io.BytesIO(binary[start:start + view['byteLength']])).convert('RGBA')
    else:
        im = Image.new('RGBA', (4, 4), (255, 255, 255, 255))
    pixels = np.asarray(im.resize((TILE, TILE), Image.Resampling.LANCZOS)).astype(float) / 255
    # the colour factor is linear, the texture stays sRGB
    linear = np.where(pixels[:, :, :3] <= .04045, pixels[:, :, :3] / 12.92, ((pixels[:, :, :3] + .055) / 1.055) ** 2.4) * factor[:3]
    pixels[:, :, :3] = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    pixels[:, :, 3] = 1
    return Image.fromarray(np.round(np.clip(pixels, 0, 1) * 255).astype('uint8'))


def _fmt(values):
    return ' '.join(format(float(v), '.9g') for v in np.asarray(values).ravel())


def convert(glb, out):
    """Write the three avatar files for a GLB into the folder ``out``."""
    doc, binary, accessor = read_glb(glb)
    if len(doc.get('skins', [])) != 1:
        raise ValueError('Expected one skeleton')
    joints = doc['skins'][0]['joints']; world = global_frames(doc)
    source = [doc['nodes'][j]['name'].split(':')[-1] for j in joints]
    if set(source) - SOURCE.keys():
        raise ValueError(f'Unmapped joints: {sorted(set(source) - SOURCE.keys())}')
    controls = np.array([NAMES.index(SOURCE[n]) for n in source])
    residual = np.stack([world[j] for j in joints]) @ accessor(doc['skins'][0]['inverseBindMatrices'])
    if float(np.max(np.abs(residual - residual[0]))) > 2e-5:
        raise ValueError('The model is not in its bind pose')
    to_skin = TO_SKIN @ residual[0]
    bind = np.tile(np.eye(4), (len(NAMES), 1, 1)); bind[:, :3, :3] = np.array(SKELETON['bind_rotation']).reshape(-1, 3, 3); placed = set()
    for j, c in zip(joints, controls):  # a control sits at the first of its joints
        if c not in placed:
            bind[c, :3, 3] = (TO_SKIN @ world[j])[:3, 3]; placed.add(c)
    bind[NAMES.index('jaw'), :3, 3] = bind[NAMES.index('head'), :3, 3] + JAW; placed.add(NAMES.index('jaw'))
    if len(placed) != len(NAMES):
        raise ValueError(f'The model lacks {[n for i, n in enumerate(NAMES) if i not in placed]}')

    materials = sorted({p.get('material', 0) for m in doc['meshes'] for p in m['primitives']})
    cols = min(4, len(materials)); stride = TILE + 2 * PAD
    atlas = Image.new('RGBA', (cols * stride, ((len(materials) + cols - 1) // cols) * stride), (0, 0, 0, 0)); corner = {}
    for slot, index in enumerate(materials):
        im = tile(doc, binary, index); x = (slot % cols) * stride + PAD; y = (slot // cols) * stride + PAD
        atlas.paste(im, (x, y)); atlas.paste(im.crop((0, 0, 1, TILE)).resize((PAD, TILE)), (x - PAD, y))
        atlas.paste(im.crop((TILE - 1, 0, TILE, TILE)).resize((PAD, TILE)), (x + TILE, y))
        atlas.paste(im.crop((0, 0, TILE, 1)).resize((TILE, PAD)), (x, y - PAD))
        atlas.paste(im.crop((0, TILE - 1, TILE, TILE)).resize((TILE, PAD)), (x, y + TILE))
        corner[index] = (x, y)

    V, W, UV, F, offset = [], [], [], [], 0
    for node in doc['nodes']:
        if 'mesh' not in node:
            continue
        mesh = doc['meshes'][node['mesh']]
        if node.get('skin') != 0 or np.any(np.asarray(node.get('weights', mesh.get('weights', []))) != 0):
            raise ValueError('Expected skinned meshes without morph weights')
        for prim in mesh['primitives']:
            if prim.get('mode', 4) != 4 or prim.get('extensions'):
                raise ValueError('Expected uncompressed triangles')
            a = prim['attributes']; v = accessor(a['POSITION']).astype(float)
            v = v[:, :1] * to_skin[:3, 0] + v[:, 1:2] * to_skin[:3, 1] + v[:, 2:3] * to_skin[:3, 2] + to_skin[:3, 3]
            w = merge_weights(accessor(a['JOINTS_0']).astype(int), accessor(a['WEIGHTS_0']).astype(float), controls, len(NAMES))
            uv = accessor(a['TEXCOORD_0']).astype(float); x, y = corner[prim.get('material', 0)]
            if uv.min() < -1e-6 or uv.max() > 1 + 1e-6:
                raise ValueError('Expected texture coordinates inside the unit square')
            uv = np.clip(uv, 0, 1)
            uv[:, 0] = (x + .5 + uv[:, 0] * (TILE - 1)) / atlas.width
            uv[:, 1] = 1 - (y + .5 + uv[:, 1] * (TILE - 1)) / atlas.height
            face = accessor(prim['indices']).reshape(-1, 3).astype(int)
            if doc['materials'][prim.get('material', 0)].get('doubleSided'):  # MuJoCo draws one side: the back faces follow
                face = np.concatenate([face, face[:, ::-1] + len(v)]); v = np.concatenate([v, v]); w = np.concatenate([w, w]); uv = np.concatenate([uv, uv])
            V.append(v); W.append(w); UV.append(uv); F.append(face + offset); offset += len(v)
    V, W, UV, F = (np.concatenate(x) for x in (V, W, UV, F))
    if not .8 < np.ptp(V[:, 1]) < 2.5:
        raise ValueError('The model is not in metres')

    root = ET.Element('mujoco', model=Path(glb).stem); assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'texture', name='human_albedo', type='2d', file='albedo.png', vflip='true')
    ET.SubElement(assets, 'material', name='human_material', texture='human_albedo', texuniform='false', rgba='1 1 1 1', specular='.1', shininess='.1')
    body = ET.SubElement(root, 'worldbody')
    skin = ET.SubElement(ET.SubElement(root, 'deformable'), 'skin', name='human_skin', material='human_material', group='5',
                         vertex=_fmt(V), texcoord=_fmt(UV), face=' '.join(map(str, F.ravel())))
    for i, name in enumerate(NAMES):
        quat = _fmt(Rotation.from_matrix(bind[i, :3, :3]).as_quat()[[3, 0, 1, 2]])
        ET.SubElement(body, 'body', name='human_' + name, mocap='true', pos=_fmt(bind[i, :3, 3]), quat=quat)
        ids = np.flatnonzero(W[:, i] > 0)
        if len(ids):
            ET.SubElement(skin, 'bone', body='human_' + name, bindpos=_fmt(bind[i, :3, 3]), bindquat=quat,
                          vertid=' '.join(map(str, ids)), vertweight=_fmt(W[ids, i]))
    out.mkdir(parents=True, exist_ok=True)
    atlas.save(out / 'albedo.png')
    ET.ElementTree(root).write(out / 'human.xml', encoding='unicode')
    np.savez_compressed(out / 'rig.npz', vertices=V, weights=W, bind=bind, names=np.array(NAMES), parents=np.array(PARENTS))


def fetch(path):
    print(f'downloading {URL}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True); part = path.with_suffix('.part')
    with urllib.request.urlopen(URL) as r, open(part, 'wb') as f:
        for block in iter(lambda: r.read(1 << 20), b''):
            f.write(block)
    part.rename(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--glb', type=Path, default=None, help=f'{NAME}.glb (default: downloaded into <data>/avatar)')
    a = p.parse_args(argv)
    manifest = json.loads((build.RECIPES / 'manifest.json').read_text()); out = store.avatar_dir()
    have = [f for f in FILES if (out / f).exists()]
    if len(have) == len(FILES):
        if not build.rig_matches(manifest):
            raise SystemExit(f'{out} holds another avatar than the one the recipes were made with: move it away and run again')
        print(f'avatar: {out} is in place'); return
    if have:
        raise SystemExit(f'{out} holds {have} only: move them away and run again')
    glb = a.glb or out / f'{NAME}.glb'
    if not glb.exists():
        fetch(glb)
    if build.sha256(glb) != manifest['avatar']['glb']:
        raise SystemExit(f'{glb} is not the model the recipes were made with')
    convert(glb, out)
    if not build.rig_matches(manifest):
        raise SystemExit(f'the avatar built in {out} differs from the one the recipes were made with')
    import mujoco
    model = mujoco.MjModel.from_xml_path(str((out / 'human.xml').resolve()))
    if (model.nskin, model.nq, model.ngeom, model.nmocap) != (1, 0, 0, len(NAMES)):
        raise SystemExit(f'{out / "human.xml"} did not compile to one skin on {len(NAMES)} mocap bodies')
    print(f'avatar: {model.skin_vertnum[0]} vertices, {model.skin_facenum[0]} faces -> {out}')


if __name__ == '__main__':
    main()
