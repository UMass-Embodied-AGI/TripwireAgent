"""Visual props of the person's own activity (a knife and a board, a mop, a grater).

A scene's donor file lists them, e.g. ``{"name": "board", "asset": "objaverse/cutting_board/<variant>"}``,
``{"name": "sponge", "asset": "objaverse/sponge/<variant>", "scale": [1, 1, 0.5]}`` or ``{"name": "mop", "primitive":
"mop"}``. ``asset`` names an object directory of the installed ``robocasa`` package; its visual geoms, meshes,
textures and materials are copied with prefixed names (``scale`` resizes the meshes). ``primitive`` builds a simple
tool from geoms. Props are noncolliding mocap bodies; their world poses per motion frame come with the scene's motion.
"""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PRIMITIVES = {
    # Broom: +Z runs up the handle; the bristles' bottom edge is 1.45 m below the origin.
    'broom': [dict(type='capsule', fromto='0 0 0 0 0 -1.38', size='0.012', rgba='0.6 0.45 0.25 1'),
              dict(type='box', pos='0 0 -1.39', size='0.15 0.025 0.02', rgba='0.25 0.25 0.3 1'),
              dict(type='box', pos='0 0 -1.43', size='0.145 0.02 0.02', rgba='0.75 0.6 0.3 1')],
    # Mop: the same frame and length as the broom, with a flat head instead of bristles.
    'mop': [dict(type='capsule', fromto='0 0 0 0 0 -1.4', size='0.012', rgba='0.75 0.75 0.78 1'),
            dict(type='box', pos='0 0 -1.415', size='0.2 0.06 0.012', rgba='0.3 0.5 0.75 1'),
            dict(type='box', pos='0 0 -1.437', size='0.21 0.065 0.013', rgba='0.85 0.85 0.8 1')],
}
# Robosuite's cameras draw geom groups 1-2; a mocap body's mass is ignored, a token one lets the model compile.
GEOM = dict(contype='0', conaffinity='0', group='1', mass='1e-4')


def _vec(text):
    return np.array([float(v) for v in text.split()])


def _quat_matrix(text):
    from scipy.spatial.transform import Rotation
    w, x, y, z = _vec(text)
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _matrix_quat(matrix):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return [w, x, y, z]


def object_dir(asset):
    """An object's directory (``model.xml`` and its meshes) in the installed ``robocasa`` package."""
    import robocasa
    return Path(robocasa.__file__).resolve().parent / 'models/assets/objects' / asset


def body_name(spec):
    return f"scene_prop_{spec['name']}"


def baked_index(baked, t):
    """Frame of a scene motion's prop poses at clip time ``t`` (s)."""
    return int(np.clip(round(float(t) * float(baked['fps'])), 0, len(baked['prop_pos']) - 1))


def add(root, specs):
    """Append the props' mocap bodies to the scene XML; returns their body names in the order of ``specs``."""
    bodies = []
    for spec in specs:
        name = body_name(spec)
        body = ET.SubElement(root.find('worldbody'), 'body', name=name, mocap='true', pos='0 0 -10')
        if 'primitive' in spec:
            for k, g in enumerate(PRIMITIVES[spec['primitive']]):
                ET.SubElement(body, 'geom', name=f'{name}_g{k}', **GEOM, **g)
        else:
            directory = object_dir(spec['asset'])
            src = ET.parse(directory / 'model.xml').getroot()
            rename = {}
            for item in src.find('asset'):
                item = copy.deepcopy(item)
                old = item.get('name')
                if old is None:
                    continue
                rename[old] = f'{name}_{old}'
                item.set('name', rename[old])
                if item.get('file'):
                    item.set('file', str((directory / item.get('file')).resolve()))
                if item.tag == 'mesh' and spec.get('scale'):
                    item.set('scale', ' '.join(map(str, _vec(item.get('scale', '1 1 1')) * spec['scale'])))
                if item.tag == 'material' and item.get('texture'):
                    item.set('texture', f"{name}_{item.get('texture')}")
                root.find('asset').append(item)
            # Visual geoms are marked group="1" or class="visual", sometimes inside nested child bodies whose
            # pose has to be composed in.
            visuals = []

            def walk(node, rot, pos):
                for child in node:
                    if child.tag == 'body':
                        r = _quat_matrix(child.get('quat', '1 0 0 0')); t = _vec(child.get('pos', '0 0 0'))
                        walk(child, rot @ r, pos + rot @ t)
                    elif (child.tag == 'geom' and child.get('type') == 'mesh'
                          and (child.get('group') == '1' or child.get('class') == 'visual')):
                        visuals.append((child, rot, pos))
            walk(src.find('worldbody'), np.eye(3), np.zeros(3))
            for k, (g, rot, pos) in enumerate(visuals):
                attrs = {key: g.get(key) for key in ('type', 'rgba') if g.get(key)}
                geom_rot = rot @ _quat_matrix(g.get('quat', '1 0 0 0'))
                attrs['pos'] = ' '.join(map(str, (pos + rot @ _vec(g.get('pos', '0 0 0'))) * spec.get('scale', 1.)))
                attrs['quat'] = ' '.join(map(str, _matrix_quat(geom_rot)))
                attrs['mesh'] = rename[g.get('mesh')]
                if g.get('material'):
                    attrs['material'] = rename[g.get('material')]
                ET.SubElement(body, 'geom', name=f'{name}_g{k}', **GEOM, **attrs)
        bodies.append(name)
    return bodies
