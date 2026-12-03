import numpy as np
from scipy.spatial.transform import Rotation

from robohd.motion import bvh

BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 5 0
    }
  }
}
MOTION
Frames: 3
Frame Time: 0.5
0 90 0 0 0 0 0 0 0
10 90 0 0 0 90 90 0 0
20 90 0 0 0 0 0 0 0
"""


def test_parse_and_sample(tmp_path):
    path = tmp_path / 'clip.bvh'; path.write_text(BVH)
    names, parents, offsets, channels, motion, frame_time = bvh.parse(path)
    assert names == ['Hips', 'Spine'] and parents.tolist() == [-1, 0] and frame_time == .5 and motion.shape == (3, 9)
    clip = bvh.Clip(path)
    assert clip.duration == 1.
    rot, pos = clip.sample([0., .5, .25])
    euler = lambda *a: Rotation.from_euler('ZXY', a, degrees=True).as_matrix()
    assert np.allclose(pos[1, 0], [10, 90, 0]) and np.allclose(pos[1, 1], [10, 100, 0])
    assert np.allclose(rot[1, 0], euler(0, 0, 90)) and np.allclose(rot[1, 1], euler(0, 0, 90) @ euler(90, 0, 0))
    # half way: translation interpolated, rotation slerped, bone length kept
    assert np.allclose(pos[2, 0], [5, 90, 0]) and np.allclose(pos[2, 1], [5, 100, 0]) and np.allclose(rot[2, 0], euler(0, 0, 45))
    assert np.allclose(clip.sample([5.])[1], clip.sample([1.])[1])  # clamped to the clip
