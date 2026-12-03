"""The tripwire: the sandbox, the memory and the vision model's limits."""
import unittest

import numpy as np

from trip import tripwire as W

COUNTING = '''def monitor(state, memory):
    n = 1 if memory is None else memory[0] + 1
    if n >= 4:
        return (n, 'seen'), f"frame {n} since the turn, tool {state['tool']} {state['tool_t']:.2f} s, done {state['tool_done']}"
    return (n, 'seen'), False
'''

NEVER = 'def monitor(state, memory):\n    return memory, False\n'

BAD_RETURN = '''def monitor(state, memory):
    return 'just a string'
'''

ROBOT = '''def monitor(state, memory):
    mask = state['robot']['rear_left']
    if mask.any():
        return memory, f"robot in rear_left: {int(mask.sum())} pixels, left {int(state['robot']['left'].sum())}"
    return memory, False
'''

BIG_MEMORY = '''import numpy as np
def monitor(state, memory):
    return (np.zeros((4000, 4000), np.float64),), False
'''

POINTING = '''import re
import numpy as np
def monitor(state, memory):
    big = np.repeat(np.repeat(state['images']['rear_left'], 2, 0), 2, 1)
    said = vlm('Where is the person? Reply with one line: POINT: (x, y) or POINT: none', [big], 40)
    m = re.search(r'POINT: \\((\\d+), (\\d+)\\)', said)
    if m:
        h, w = state['depth']['rear_left'].shape
        r, c = int(int(m.group(2)) * h / 1000), int(int(m.group(1)) * w / 1000)
        window = state['depth']['rear_left'][slice(r, r + 1), slice(c, c + 1)]
        return memory, f"person at {r} {c}, {float(window.min()):.1f} m"
    return memory, False
'''


def sense(depth=1.):
    images = {c: np.zeros((8, 8, 3), np.uint8) for c in W.CAMERAS}
    images['rear_left'] = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    return {'t': 0., 'images': images, 'depth': {c: np.full((8, 8), depth) for c in W.CAMERAS},
            'robot': {c: np.zeros((8, 8), bool) for c in W.CAMERAS}, 'gripper': [.5, 0., 1.], 'fingers_m': .06}


class TriggerFunction(unittest.TestCase):
    def test_the_source_must_define_monitor_of_state_and_memory(self):
        for source, why in (('def check(a, b, c):\n    return None, False\n', 'no def monitor(state, memory)'),
                            ('def monitor(a):\n    return None, False\n', 'monitor must take exactly (state, memory)'),
                            ('import os\ndef monitor(a, b):\n    return None, False\n', 'import of os'),
                            ('def monitor(a, b):\n    return open, False\n', 'open is not allowed'),
                            ('def monitor(a, b):\n    return a.__class__, False\n', 'attribute __class__ is not allowed'),
                            ('x' * (W.SOURCE_CHARS + 1), 'over 6000 characters')):
            with self.assertRaises(W.Refused) as got:
                W.compile_tripwire(source)
            self.assertIn(why, str(got.exception))
        W.compile_tripwire(COUNTING)

    def test_the_memory_is_a_tuple_of_standard_types_within_the_cap(self):
        self.assertEqual(W.memory_bytes(None), 0)
        self.assertEqual(W.memory_bytes((np.zeros((2, 3), np.float32), 'ab', 1, 2.5, True, None, (np.ones(4, np.uint8),))),
                         24 + 2 + 8 + 8 + 8 + 4)
        for bad in ([1, 2], (object(),), (np.array(['a']),), {'a': 1}):
            with self.assertRaises(ValueError):
                W.memory_bytes(bad)
        self.assertEqual(W.memory_cap(256), 2 * 5 * (256 * 256 * 3 + 256 * 256 * 4))
        with self.assertRaises(ValueError) as got:
            W.check_memory((np.zeros(100, np.float64),), cap=400)
        self.assertIn('over the 0.00 MB allowed', str(got.exception))

    def test_the_default_asks_when_the_tool_is_over_or_after_a_while(self):
        trigger = W.Tripwire(transport=W.dry_transport(), every_s=1., cap=10 ** 6)
        self.assertTrue(trigger.default and not trigger.robot)
        trigger.new_turn(0)
        self.assertIsNone(trigger.check(10, sense(), tool='vla', tool_t=.5))
        hit = trigger.check(20, sense(), tool='vla', tool_t=1.)
        self.assertEqual(hit['event']['said'], '1.0 s since your last turn')
        self.assertEqual(hit['pictures'], [])                         # the default senses no camera
        trigger.new_turn(20)
        hit = trigger.check(21, sense(), tool='gripper', tool_t=.7, tool_done=True)
        self.assertEqual(hit['event']['said'], 'the tool is over')

    def test_a_function_keeps_its_memory_between_frames_and_begins_anew_each_turn(self):
        trigger = W.Tripwire(transport=W.dry_transport(), cap=10 ** 6)
        out = trigger.set(0, COUNTING, ['rear_left', 'wrist'])
        self.assertEqual((out['status'], out['cameras'], out['memory_cap_mb']), ('set', ['rear_left', 'wrist'], 1.))
        self.assertTrue(trigger.robot)                                # the robot's own pixels sensed for a function set
        trigger.new_turn(0)
        for frame in range(1, 4):
            self.assertIsNone(trigger.check(frame, sense(), tool='vla', tool_t=frame * .05))
        self.assertEqual(trigger.memory, (3, 'seen'))
        hit = trigger.check(4, sense(), tool='vla', tool_t=.2)
        self.assertEqual(hit['event']['said'], 'frame 4 since the turn, tool vla 0.20 s, done False')
        self.assertEqual([p[0] for p in hit['pictures']], ['rear_left camera when the monitor triggered (0.2 s)',
                                                         'wrist camera when the monitor triggered (0.2 s)'])
        self.assertTrue(hit['pictures'][0][2] and not hit['pictures'][1][2])   # a human camera's picture, a robot's
        self.assertFalse(trigger.default)                                # it stays
        trigger.new_turn(4)
        self.assertIsNone(trigger.memory)
        self.assertIsNone(trigger.check(5, sense(), tool='wait', tool_t=.05))
        self.assertEqual(trigger.memory, (1, 'seen'))
        report = trigger.report()
        self.assertEqual((report['sets'], report['checks'], report['triggered'], report['errors'], report['memory_max_bytes']),
                         (1, 5, 1, 0, 8 + 4))

    def test_a_wrong_return_or_an_oversize_memory_asks_with_the_error_and_loses_the_memory(self):
        trigger = W.Tripwire(transport=W.dry_transport(), cap=1000)
        trigger.set(0, BAD_RETURN, [])
        hit = trigger.check(1, sense(), tool='vla')
        self.assertEqual(hit['event']['error'], 'ValueError: monitor must return (memory, trigger)')
        trigger.set(1, BIG_MEMORY, [])
        hit = trigger.check(2, sense(), tool='vla')
        self.assertIn('ValueError: the memory is 128.00 MB, over the 0.00 MB allowed', hit['event']['error'])
        self.assertIsNone(trigger.memory)
        self.assertEqual(trigger.report()['errors'], 2)
        out = trigger.set(3, 'def monitor(', [])
        self.assertEqual((out['status'], out['kept']), ('refused', 'the last one'))
        out = trigger.set(4, '', [])
        self.assertEqual(out['status'], 'default')


class Vlm(unittest.TestCase):
    """vlm(): the question goes as written, and a reply's point is measured for the record."""

    def test_the_question_goes_as_written_and_a_point_is_measured_against_the_truth(self):
        asked = []

        def model(prompt, images, max_new_tokens=128):
            asked.append((prompt, np.asarray(images[0]).shape, max_new_tokens))
            return 'POINT: (500, 250)'
        trigger = W.Tripwire(transport=model, cap=10 ** 6)
        trigger.set(0, POINTING, ['rear_left'])
        seen = []
        trigger.evaluate = lambda camera, row, col, depth, robot: seen.append((camera, row, col, float(depth.max()))) or {'gap': 1.2}
        hit = trigger.check(1, sense(2.), tool='vla')
        self.assertEqual(hit['event']['said'], 'person at 2 4, 2.0 m')     # slice among the builtins
        self.assertIsNone(trigger.now['last_trigger'])                      # nothing had triggered before this frame
        trigger.set(1, 'def monitor(state, memory):\n    return (str(state["last_trigger"]),), False', ['rear_left'])
        trigger.new_turn(1)
        self.assertIsNone(trigger.check(5, sense(2.), tool='vla'))
        self.assertEqual(trigger.memory, ("{'s_ago': 0.2, 'said': 'person at 2 4, 2.0 m'}",))   # the last trigger, across the turn
        self.assertEqual(asked, [('Where is the person? Reply with one line: POINT: (x, y) or POINT: none', (16, 16, 3), 40)])
        self.assertEqual(seen, [('rear_left', 2., 4., 2.)])          # thousandths of the doubled picture: pixels of the 8 x 8
        report = trigger.report()
        self.assertEqual((report['vlm_calls'], len(report['points'])), (1, 1))
        self.assertEqual({k: report['points'][0][k] for k in ('frame', 'camera', 'said', 'gap')},
                         {'frame': 1, 'camera': 'rear_left', 'said': 'point', 'gap': 1.2})
        self.assertIsNone(W.picture_camera(np.zeros((3, 3, 3), np.uint8), sense()['images']))
        self.assertTrue(W.said_yes('Yes, a person.') and not W.said_yes('No') and 'said_yes' in trigger.namespace())
        model_points = W.dry_transport()                             # the stand-in model: a point every third question
        self.assertEqual([model_points('q', [None]) for _ in range(3)], ['POINT: none', 'POINT: none', 'POINT: (500, 500)'])

    def test_two_calls_a_frame_at_most_and_max_tokens_cut_to_64(self):
        asked = []
        trigger = W.Tripwire(transport=lambda prompt, images, tokens: asked.append(tokens) or 'POINT: none', cap=10 ** 6)
        three = '''def monitor(state, memory):
    for tokens in (None, 500, 20):
        vlm('Where is the person? POINT: (x, y) or POINT: none', [state['images']['rear_left']], tokens)
    return memory, False
'''
        trigger.set(0, three.replace('(None, 500, 20)', '(None, 500)'), ['rear_left'])
        self.assertIsNone(trigger.check(1, sense(), tool='vla'))
        self.assertIsNone(trigger.check(2, sense(), tool='vla'))     # two again on the next frame
        self.assertEqual(asked, [64, 64, 64, 64])                     # the default, and 500 cut to 64
        trigger.set(2, three, ['rear_left'])
        hit = trigger.check(3, sense(), tool='vla')
        self.assertEqual(hit['event']['error'], 'VlmLimit: vlm() called more than 2 times on one frame')
        caught = three.replace("        vlm(", "        try:\n            vlm(").replace(
            "[state['images']['rear_left']], tokens)", "[state['images']['rear_left']], tokens)\n        except Exception:\n            pass")
        trigger.set(3, caught, ['rear_left'])
        hit = trigger.check(4, sense(), tool='vla')                   # caught by the function: the check fails all the same
        self.assertEqual(hit['event']['error'], 'VlmLimit: vlm() called 3 times on one frame, 2 at most')
        report = trigger.report()
        self.assertEqual((report['vlm_calls'], report['vlm_calls_refused'], report['vlm_calls_a_frame'], report['vlm_max_tokens']),
                         (8, 2, 2, 64))
        self.assertEqual(asked[4:], [64, 64, 64, 64])


if __name__ == '__main__':
    unittest.main()
