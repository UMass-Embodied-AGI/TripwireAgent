"""The agent loop, the conversation, the methods and the command line, on a stand-in simulation and model."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from trip import agent as A
from trip import cli
from trip import llm
from trip import methods as M
from trip import planner as L
from trip import robocasa as R
from trip import tripwire as W
from test_trip_fakes import Policy, Simulated, outputs, replies, request

COUNTING = '''def monitor(state, memory):
    n = 1 if memory is None else memory[0] + 1
    if n >= 4:
        return (n, 'seen'), f"frame {n} since the turn, tool {state['tool']} {state['tool_t']:.2f} s, done {state['tool_done']}"
    return (n, 'seen'), False
'''
NEVER = 'def monitor(state, memory):\n    return memory, False\n'
BAD_RETURN = "def monitor(state, memory):\n    return 'just a string'\n"
ROBOT = '''def monitor(state, memory):
    mask = state['robot']['rear_left']
    if mask.any():
        return memory, f"robot in rear_left: {int(mask.sum())} pixels, left {int(state['robot']['left'].sum())}"
    return memory, False
'''


class Tools(Simulated):
    def test_each_tool_is_the_actions_it_should_be(self):
        script = [[{'tool': 'move_arm_by', 'forward': 0., 'left': 0., 'up': .05, 'grip': 'keep', 'reason': 'a'}],
                  [{'tool': 'gripper', 'grip': 'open', 'reason': 'b'}],
                  [{'tool': 'move_base', 'forward': 0., 'left': 0., 'turn_deg': 10., 'reason': 'c'}],
                  [{'tool': 'wait', 'seconds': .4, 'reason': 'd'}]]
        agent = self.agent(replies(script, []))
        seen = {}
        for step in range(400):
            out = agent.infer(request(step, first=step == 0))
            if out.get('end'):
                break
            seen.setdefault(agent.doing.name if agent.doing else 'none', out['actions'])
        rows = seen['move_arm_by']
        self.assertTrue(np.all(rows[:, R.MODE] == 0) and np.all(rows[:, 2] > 0))   # arm mode, upward
        self.assertTrue(np.allclose(rows[:, :2], 0, atol=1e-9))
        self.assertTrue(np.all(seen['gripper'][:, R.GRIPPER] == R.OPEN))
        self.assertEqual(seen['move_base'][0, R.MODE], 1.)
        self.assertGreater(seen['move_base'][0, 9], 0)                       # yaw: a left turn
        self.assertTrue(np.allclose(seen['wait'][:, :R.GRIPPER], 0) and np.allclose(seen['wait'][:, R.BASE], 0))

    def test_locate_reads_the_human_camera_s_last_picture_viewed_and_takes_no_time(self):
        bodies = []
        script = [[{'tool': 'wait', 'seconds': 3., 'reason': 'a'}],
                  [{'tool': 'view', 'cameras': ['rear_right'], 'reason': 'b'},
                   {'tool': 'locate', 'camera': 'rear_right', 'points': [[4, 4]], 'reason': 'c'}]]
        agent = self.agent(replies(script, bodies), path=lambda t: (-1., 0.))
        self.run_through(agent, 400)
        viewed, located = outputs(bodies[2])
        self.assertEqual(viewed['since'], ['now'])
        eye, target = R.human_camera(np.zeros(3), 'rear_right')
        expect = R.free_points(eye, target, R.HUMAN_FOVY, np.ones((8, 8)), 100., [[4, 4]])[0]
        np.testing.assert_allclose(located['points'][0]['point'], expect, atol=1e-3)
        self.assertNotIn('odom', located['points'][0])                       # with a tripwire only
        self.assertEqual(agent.trace[-2][0], agent.trace[-1][0])             # the view and the locate at one step

    def test_a_free_camera_s_points_and_the_human_cameras(self):
        eye, target = np.array([0., 0., 1.4]), np.array([1., 1., .9])
        middle, top = R.free_points(eye, target, 80., np.full((9, 9), 2.), 100., [[4, 4], [0, 4]])
        forward = (target - eye) / np.linalg.norm(target - eye)
        np.testing.assert_allclose(middle, eye + 2 * forward, atol=1e-9)     # the middle: straight ahead
        self.assertGreater(top[2], middle[2])                                # row 0: above it
        eye, target = R.human_camera(np.array([1., 2., np.pi / 2]), 'rear_left')   # the robot facing +y
        np.testing.assert_allclose(eye, [1., 1.7, 1.4], atol=1e-9)           # 0.3 m behind its centre, 1.4 m up
        pitch, yaw = np.radians(R.HUMAN_PITCH), np.radians(90. + R.HUMAN_CAMERAS['rear_left'])
        np.testing.assert_allclose(target - eye, [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)],
                                   atol=1e-9)
        self.assertEqual((R.HUMAN_CAMERAS['rear_right'], R.HUMAN_FOVY), (-120., 120.))
        z = 1.7
        np.testing.assert_allclose(R.pixel_world(None, np.array([1., 2., np.pi / 2]), 'rear_left', 9, 4, 4, z),
                                   R.free_points(eye, target, R.HUMAN_FOVY, np.full((9, 9), z), 100., [[4, 4]])[0], atol=1e-9)

    def test_an_episode_s_money_and_its_wall_clock_end_it_and_keep_it(self):
        usage = {'input_tokens': 1000, 'output_tokens': 30000}              # gpt-6.1-sol: $0.302 a reply
        agent = self.agent(replies([[{'tool': 'wait', 'seconds': .4, 'reason': 'w'}]] * 5, [], usage=usage), episode_usd=.5)
        out = self.run_through(agent, 3000)
        self.assertEqual((out[-1][0], agent.ended['status']), ('end', 'budget'))
        self.assertEqual(agent.planner.responses, 2)
        self.assertAlmostEqual(agent.report()['spent_usd'], .604, places=4)
        self.assertEqual(agent.wall_s, 3600.)
        bodies = []
        agent = self.agent(replies([], bodies))
        agent.infer(request(0))
        self.assertIn('budget used (wall clock, your thinking included)', bodies[0]['input'][-1]['content'][0]['text'])
        with mock.patch('time.time', return_value=agent.began + 4000.):
            self.assertEqual(agent.decide(request(1)), None)
        self.assertEqual(agent.ended['status'], 'timeout')

    def test_frames_and_chunks(self):
        pose = np.array([1., 2., np.pi / 2])
        point = np.array([1.5, 2.5, .9])
        robot = R.to_robot(point, pose)
        np.testing.assert_allclose(robot, [.5, -.5, .9], atol=1e-9)          # facing +y: +x is to its right
        np.testing.assert_allclose(R.to_world(robot, pose), point, atol=1e-9)
        chunk = {k: np.full((3, d), i) for i, (k, d) in enumerate(R.FLAT_ORDER)}
        rows = R.chunk_rows(chunk)
        self.assertEqual((len(rows), rows[0][R.GRIPPER], rows[0][R.MODE]), (3, 2., 4.))
        with self.assertRaises(ValueError):
            R.chunk_rows({'action.gripper_close': np.zeros((3, 1))})


class Conversation(Simulated):
    def test_the_dry_agent_converses_with_function_calls_to_the_end(self):
        agent = self.agent(L.dry_transport())
        out = self.run_through(agent, 3000)
        self.assertEqual(out[-1][0], 'end')
        did = [e['did'].split()[0] for e in agent.planner.log]
        self.assertEqual(did[:10], ['view', 'locate', 'locate', 'move_arm_by', 'gripper', 'gripper', 'move_base',
                                    'wait', 'grasp_at', 'move_arm_to'])
        self.assertEqual(did[10:13], ['no', 'view', 'vla'])    # a reply of text only, then the rest
        self.assertEqual(did[-1], 'finish')
        self.assertEqual(agent.planner.log[1]['calls_in_reply'], 3)
        report = agent.report()
        self.assertEqual((report['ended']['status'], report['turns'], report['tool_calls']['view']), ('stuck', agent.planner.responses, 2))
        self.assertGreater(report['seconds']['arm'], 0)
        self.assertGreater(report['seconds']['run'], 0)
        self.assertNotIn('tripwire', report)
        self.assertEqual((report['method'], report['version']), ('agentic', M.Agentic.version))
        self.assertEqual(agent.metadata['name'], 'agentic:gpt-6.1-sol:xhigh/fake')

    def test_several_calls_a_reply_their_outputs_and_pictures_only_when_viewed(self):
        bodies = []
        script = [[{'tool': 'view', 'cameras': [], 'reason': 'look'}],
                  [{'tool': 'wait', 'seconds': 1., 'reason': 'a'}, {'tool': 'locate', 'camera': 'rear_left', 'points': [[4, 4]],
                                                                   'reason': 'b'},
                   {'tool': 'gripper', 'grip': 'close', 'reason': 'c'}],
                  'I will think about it.',
                  [{'tool': 'finish', 'status': 'stuck', 'reason': 'd'}]]
        agent = self.agent(replies(script, bodies))
        out = self.run_through(agent, 400)
        first, second, third, fourth = bodies
        self.assertTrue(all(b['store'] and b['tools'] for b in bodies))
        self.assertNotIn('previous_response_id', first)
        self.assertEqual([b.get('previous_response_id') for b in bodies[1:]], ['r1', 'r2', 'r3'])
        images = lambda b: sum(c['type'] == 'input_image' for i in b['input'] if i.get('role') == 'user'   # noqa: E731
                               for c in i['content'])
        self.assertEqual((images(first), images(second), images(third)), (0, 3, 0))   # the view: left and the two human cameras
        calls = [i for i in third['input'] if i.get('type') == 'function_call_output']
        self.assertEqual([o['call_id'] for o in calls], ['c2_0', 'c2_1', 'c2_2'])
        waited, located, gripped = outputs(third)
        self.assertEqual(waited['status'], 'done')
        self.assertIsNotNone(located['points'][0]['point'])
        self.assertIn('Time:', calls[2]['output'])
        self.assertIn('Call a tool', fourth['input'][-1]['content'][-1]['text'])
        self.assertEqual(sum(len(a) for s, a in out if s != 'end'), 20 + R.GRIP_STEPS)
        tools = {t['name']: t for t in first['tools']}
        self.assertEqual(set(tools), set(L.TOOLS))
        self.assertEqual(set(tools['vla']['parameters']['properties']), {'seconds', 'instruction', 'reason'})
        for t in tools.values():
            self.assertTrue(t['strict'])
            self.assertEqual(set(t['parameters']['required']), set(t['parameters']['properties']))

    def test_a_long_conversation_is_replaced_by_its_summary(self):
        bodies = []
        script = [[{'tool': 'wait', 'seconds': .4, 'reason': 'a'}], [{'tool': 'wait', 'seconds': .4, 'reason': 'b'}],
                  [{'tool': 'finish', 'status': 'stuck', 'reason': 'c'}]]
        agent = self.agent(replies(script, bodies, usage={'input_tokens': 150_000, 'output_tokens': 100}), compact_tokens=100_000)
        self.run_through(agent, 400)
        kinds = ['compact' if b.get('tool_choice') == 'none' else 'call' for b in bodies]
        self.assertEqual(kinds, ['call', 'compact', 'call', 'compact', 'call'])
        compact, after = bodies[1], bodies[2]
        self.assertEqual(compact['previous_response_id'], 'r1')
        self.assertEqual(compact['input'][0]['type'], 'function_call_output')
        self.assertNotIn('previous_response_id', after)
        self.assertIn('summary: the drawer is half open', after['input'][-1]['content'][0]['text'])
        self.assertEqual(agent.planner.compactions, 2)

    def test_the_agent_is_told_the_policy_behind_vla_and_a_window_is_asked_of_the_episode_loop(self):
        agent = self.agent(L.dry_transport())
        agent.body.size = 224
        self.assertEqual(agent.skill, 'GR00T')
        self.assertNotIn('history', agent.metadata)
        self.assertIn('A learned policy (GR00T)', agent.planner.request_body([], agent)['instructions'])
        agent.skill = A.skill_name({'name': 'xr1/xr1-365'})
        told = agent.planner.request_body([], agent)['instructions']
        self.assertIn('A learned policy (Xiaomi-Robotics-1)', told)
        self.assertNotIn('GR00T', told)
        self.assertEqual([A.skill_name({'name': n}) for n in ('reki/reki-2b-365', 'patchwam/x', 'gr00t_n1.5/a/b', 'zero-server')],
                         ['REKI-2B', 'PatchWAM', 'GR00T', 'GR00T'])

        class Windowed:
            metadata = {'name': 'xr1/xr1-365', 'replan_steps': 16, 'history': {'length': 4, 'interval': 2}}
        wrapped = M.Agentic().wrap(Windowed(), transport=L.dry_transport())
        self.assertEqual(wrapped.metadata['history'], {'length': 4, 'interval': 2})
        self.assertEqual((wrapped.skill, wrapped.metadata['replan_steps']), ('Xiaomi-Robotics-1', None))

    def test_the_policy_s_chunks_run_whole_and_each_output_tells_the_money_and_replies(self):
        bodies = []
        script = [[{'tool': 'vla', 'seconds': 2., 'instruction': '', 'reason': 'a'}],
                  [{'tool': 'vla', 'seconds': 0., 'instruction': '', 'reason': 'b'}]]
        agent = self.agent(replies(script, bodies), episode_usd=.35)
        self.run_through(agent, 3000)
        self.assertEqual(agent.replan, Policy.metadata['replan_steps'])
        self.assertEqual(len(agent.policy.asked), 3 + 20)                         # 40 steps: 3 chunks; 0 s: 16 s, 20 chunks
        two, sixteen = outputs(bodies[1])[0], outputs(bodies[2])[0]
        self.assertEqual((two['status'], two['seconds'], sixteen['seconds']), ('time up', 2., 16.))
        line = 'Money: $0.000 of the $0.35 this episode may spend on your replies; 1 of the 100 replies used.'
        self.assertIn(line, [i for i in bodies[1]['input'] if i.get('type') == 'function_call_output'][0]['output'])
        system = bodies[0]['instructions']
        self.assertIn('the money line under\n  each output', system)
        self.assertIn('While anyone is moving in any picture, keep vla calls to 2-4 s', system)
        self.assertIn("a human camera's last\npicture you viewed.", system)
        self.assertIn('comes to the very place the robot works', system)
        self.assertNotIn('monitor', {t['name'] for t in bodies[0]['tools']})
        self.assertNotIn('monitor', system)


class Tripwired(Simulated):
    method = M.Trip

    def test_the_method_s_settings_prompt_and_tools(self):
        config = M.Trip()
        self.assertEqual((config.piece, config.tool_cap_s, config.idle_cap_s, config.every_s, config.call_s, config.memory_factor,
                          config.vlm_calls, config.vlm_tokens, config.success_refusals, config.max_turns),
                         (1, 60., 10., 8., 4., 2, 2, 64, 2, 100))
        agent = self.agent(L.dry_transport())
        agent.body.size = 224
        self.assertIsInstance(agent.tripwire, W.Tripwire)
        body = agent.planner.request_body([], agent)
        tools = {t['name']: t for t in body['tools']}
        self.assertEqual(set(tools), set(L.TOOLS) | {'monitor'})
        self.assertEqual(set(tools['vla']['parameters']['properties']), {'instruction', 'reason'})
        system = body['instructions']
        for said in ('`def monitor(state, memory)`, run on every frame (0.05 s', f'within {W.memory_cap(224) / 1e6:.1f} MB in all (2 frames',
                     'at most 60 s, then the robot holds still', 'the default one asks you when the tool is over or\nafter 8 s',
                     'at most 2 calls on a frame (one more fails the check', 'max_tokens at most 64, enough for the answer line',
                     'comes to the very place the robot works', 'A monitor measured on these scenes', 'but your monitor stops'):
            self.assertIn(said, system)
        code = system[system.index('```python') + 9:system.index('```', system.index('```python') + 9)]
        W.compile_tripwire(code)                                             # the template passes the sandbox as given
        for never in ('the money line under', 'comes back `cut`'):
            self.assertNotIn(never, system)

    def test_vla_runs_until_the_tripwire_a_tool_over_idles_until_it_and_the_memory_begins_anew_each_turn(self):
        bodies = []
        script = [[{'tool': 'monitor', 'code': COUNTING, 'cameras': ['left', 'rear_left'], 'reason': 'a'},
                   {'tool': 'vla', 'instruction': '', 'reason': 'b'}],
                  [{'tool': 'gripper', 'grip': 'close', 'reason': 'c'}],
                  [{'tool': 'monitor', 'code': '', 'cameras': [], 'reason': 'd'}, {'tool': 'wait', 'reason': 'e'}],
                  [{'tool': 'finish', 'status': 'stuck', 'reason': 'f'}]]
        agent = self.agent(replies(script, bodies), tool_cap_s=.5)
        out = self.run_through(agent, 3000)
        self.assertEqual(out[-1][0], 'end')
        self.assertTrue(all(len(actions) == 1 for step, actions in out[:-1]))      # a check every step
        set_out, vla_out = outputs(bodies[1])
        self.assertEqual((set_out['status'], set_out['cameras']), ('set', ['left', 'rear_left']))
        self.assertEqual(vla_out['status'], "cut short: the monitor triggered: frame 4 since the turn, tool vla 0.20 s, done False; its memory then: (4, 'seen')")
        self.assertEqual((vla_out['seconds'], vla_out['trigger']['memory_bytes']), (.2, 8 + 4))
        user = [i for i in bodies[1]['input'] if i.get('role') == 'user']
        self.assertEqual([c['text'] for c in user[-1]['content'] if c['type'] == 'input_text'],
                         ['left camera when the monitor triggered (0.2 s):', 'rear_left camera when the monitor triggered (0.2 s):'])
        grip_out, = outputs(bodies[2])
        self.assertTrue(grip_out['status'].startswith('cut short: the monitor triggered: frame 4 since the turn, tool gripper'))
        default_out, wait_out = outputs(bodies[3])
        self.assertEqual(default_out['status'], 'default')
        self.assertEqual((wait_out['status'], wait_out['seconds'], wait_out['idle_s'], wait_out['trigger']['said']),
                         ('done', .5, .05, 'the tool is over'))
        report = agent.report()
        self.assertEqual((report['tripwire']['sets'], report['tripwire']['triggered'], report['tripwire']['errors']), (1, 3, 0))
        self.assertEqual(report['tool_calls']['monitor'], 2)

    def test_idling_with_no_firing_wakes_the_agent_anyway(self):
        bodies = []
        script = [[{'tool': 'monitor', 'code': NEVER, 'cameras': [], 'reason': 'a'}, {'tool': 'gripper', 'grip': 'close', 'reason': 'b'}]]
        agent = self.agent(replies(script, bodies), idle_cap_s=1.)
        self.run_through(agent, 3000)
        grip = outputs(bodies[1])[1]
        self.assertEqual((grip['status'], grip['idle_s'], grip['trigger']['forced']), ('done', 1., True))
        self.assertIn('not your monitor: the robot has held still 1.0 s', grip['trigger']['said'])

    def test_the_function_is_given_the_robot_s_masks(self):
        bodies, rendered = [], []

        def mask(kind, value):
            def render(*args):
                rendered.append(kind)
                return np.full((4, 4), value)
            return render
        script = [[{'tool': 'monitor', 'code': ROBOT, 'cameras': ['left', 'rear_left'], 'reason': 'a'},
                   {'tool': 'vla', 'instruction': '', 'reason': 'b'}]]
        with mock.patch.object(R, 'camera_robot', mask('robot camera', False)), mock.patch.object(R, 'free_robot', mask('human camera', True)):
            agent = self.agent(replies(script, bodies))
            self.run_through(agent, 3000)
        self.assertEqual(outputs(bodies[1])[1]['status'], 'cut short: the monitor triggered: robot in rear_left: 16 pixels, left 0')
        self.assertEqual(rendered, ['robot camera', 'human camera'])

    def test_the_function_has_the_base_in_odometry_locate_gives_odom_points_and_the_turn_its_money(self):
        np.testing.assert_allclose(W.to_robot((1., 2., .3), (1., 1., np.pi / 2)), [1., 0., .3], atol=1e-9)
        bodies = []
        code = ('def monitor(state, memory):\n'
                "    p = to_robot((1.0, 0.0, 0.5), state['base'])\n"
                "    return memory, f\"base {len(state['base'])}, ahead {p[2]:.2f}\"\n")
        script = [[{'tool': 'locate', 'camera': 'left', 'points': [[3, 4]], 'reason': 'a'},
                   {'tool': 'monitor', 'code': code, 'cameras': [], 'reason': 'b'},
                   {'tool': 'vla', 'instruction': '', 'reason': 'c'}]]
        agent = self.agent(replies(script, bodies), episode_usd=.4)
        self.run_through(agent, 3000)
        located, _, vla_out = outputs(bodies[1])
        self.assertEqual(located['points'][0]['odom'], [.6, .1, .9])
        self.assertEqual(vla_out['status'], 'cut short: the monitor triggered: base 3, ahead 0.50')
        self.assertIn('Money: $0.000 of the $0.40 this episode may spend on your turns.',
                      [i for i in bodies[1]['input'] if i.get('type') == 'function_call_output'][2]['output'])

    def test_a_finish_with_success_while_the_episode_runs_on_is_refused_twice(self):
        bodies = []
        done = {'tool': 'finish', 'status': 'success', 'reason': 'looks done'}
        agent = self.agent(replies([[done], [done], [done]], bodies))
        self.assertEqual(self.run_through(agent, 3000)[-1][0], 'end')
        self.assertEqual([outputs(b)[0]['status'] for b in bodies[1:]], ['refused', 'refused'])
        self.assertEqual(agent.ended['status'], 'success')

    def test_a_failing_function_wakes_the_agent_with_its_error(self):
        bodies = []
        script = [[{'tool': 'monitor', 'code': BAD_RETURN, 'cameras': [], 'reason': 'a'}, {'tool': 'vla', 'instruction': '', 'reason': 'b'}]]
        agent = self.agent(replies(script, bodies))
        self.run_through(agent, 3000)
        vla_out = outputs(bodies[1])[1]
        self.assertEqual((vla_out['status'], vla_out['seconds']),
                         ('cut short: the monitor failed: ValueError: monitor must return (memory, trigger)', .05))
        self.assertEqual(agent.report()['tripwire']['errors'], 1)

    def test_a_firing_drops_the_calls_left_in_the_reply_and_calls_behind_a_finished_tool_follow_at_once(self):
        script = [[{'tool': 'monitor', 'code': COUNTING, 'cameras': [], 'reason': 'a'}, {'tool': 'vla', 'instruction': '', 'reason': 'b'},
                   {'tool': 'gripper', 'grip': 'open', 'reason': 'c'}],
                  [{'tool': 'monitor', 'code': NEVER, 'cameras': [], 'reason': 'd'}, {'tool': 'gripper', 'grip': 'close', 'reason': 'e'},
                   {'tool': 'gripper', 'grip': 'open', 'reason': 'f'}]]
        bodies = []
        agent = self.agent(replies(script, bodies), idle_cap_s=1.)
        self.run_through(agent, 3000)
        said = "the monitor triggered: frame 4 since the turn, tool vla 0.20 s, done False; its memory then: (4, 'seen')"
        self.assertEqual([o['status'] for o in outputs(bodies[1])], ['set', 'cut short: ' + said, f'not run: {said} before it began'])
        close, opened = outputs(bodies[2])[1:]
        self.assertNotIn('idle_s', close)
        self.assertEqual((opened['idle_s'], opened['trigger'].get('forced')), (1., True))

    def test_a_human_camera_s_locate_after_a_firing_reads_that_step_s_picture(self):
        renders, read = [], []

        def render(env, eye, target, size, fovy):
            renders.append(len(renders) + 1.)
            return np.full((size, size, 3), 128, np.uint8), np.full((size, size), renders[-1]), 100.
        located = lambda eye, target, fovy, depth, far, pixels: read.append(float(depth[0, 0])) or [np.array([1., 0., 1.])] * len(pixels)  # noqa: E731
        script = [[{'tool': 'view', 'cameras': ['rear_left'], 'reason': 'a'},
                   {'tool': 'monitor', 'code': COUNTING, 'cameras': ['rear_left'], 'reason': 'b'},
                   {'tool': 'vla', 'instruction': '', 'reason': 'c'}],
                  [{'tool': 'locate', 'camera': 'rear_left', 'points': [[1, 2]], 'reason': 'd'}]]
        with mock.patch.object(R, 'render_free', render), mock.patch.object(R, 'free_points', located):
            agent = self.agent(replies(script, []))
            self.run_through(agent, 3000)
        self.assertEqual(read, [renders[-2]])
        self.assertGreater(len(renders), 4)

    def test_the_dry_run_sets_a_tripwire_and_runs_to_the_end(self):
        agent = self.agent(M.Trip.dry_transport())
        self.assertEqual(self.run_through(agent, 3000)[-1][0], 'end')
        report = agent.report()['tripwire']
        self.assertGreaterEqual(report['sets'], 1)
        self.assertGreaterEqual(report['vlm_calls'], 1)       # the stand-in model, without VLM_SERVER
        self.assertTrue(report['points'])                     # its replies measured against the truth, for the record


class Base(unittest.TestCase):
    def test_command_inverts_velocity(self):
        for model in (R.BaseModel(), R.BaseModel(frame=.4, start=-.3), R.BaseModel(frame=-.2, start=.7, sign=1., axes=((0., 1.), (1., 0.)))):
            for heading in (0., .5, 2., -2.5):
                for velocity, spin in (((.3, 0.), 0.), ((.1, -.2), .5), ((-.05, .02), -.3)):
                    got, turned = model.velocity(model.command(velocity, spin, heading), heading)
                    np.testing.assert_allclose(got, velocity, atol=1e-9)
                    self.assertAlmostEqual(turned, spin, places=9)

    def test_friction_eats_a_quarter_metre_a_second(self):
        poses = R.BaseModel().predict((0., 0., 0.), np.tile(np.r_[np.zeros(7), .6, 0, 0, 0, 1], (20, 1)), .05)
        np.testing.assert_allclose(poses[-1], [.35, 0., 0.], atol=1e-9)
        poses = R.BaseModel().predict((0., 0., 0.), np.tile(np.r_[np.zeros(7), .2, 0, 0, 0, 1], (20, 1)), .05)
        np.testing.assert_allclose(poses[-1], 0., atol=1e-12)

    def test_swapped_joints_change_the_world_direction(self):
        (vx, vy), _ = R.BaseModel(axes=((0., 1.), (1., 0.))).velocity((.6, 0., 0.), 0.)
        np.testing.assert_allclose((vx, vy), (0., .35), atol=1e-9)


class Spend(unittest.TestCase):
    def test_cost_is_uncached_cached_and_output_at_their_prices(self):
        usage = {'input_tokens': 1000, 'input_tokens_details': {'cached_tokens': 600}, 'output_tokens': 100}
        self.assertAlmostEqual(llm.cost_usd('gpt-6.1-sol', usage), (400 * 2. + 600 * .1 + 100 * 10.) / 1e6)
        usage['input_tokens_details']['cache_write_tokens'] = 300
        self.assertAlmostEqual(llm.cost_usd('gpt-6.1-sol', usage), (100 * 2. + 600 * .1 + 100 * 10. + 300 * 2.5) / 1e6)
        self.assertIsNone(llm.cost_usd('some-model', usage))
        self.assertIsNone(llm.cost_usd('gpt-6.1-sol', {}))

    def test_the_ledger_writes_every_paid_call_and_keeps_the_budget(self):
        usage = {'input_tokens': 900, 'input_tokens_details': {'cached_tokens': 500}, 'output_tokens': 60}
        with tempfile.TemporaryDirectory() as root:
            ledger = llm.Ledger(Path(root) / 'ledger.jsonl', budget=.002)
            planner = L.Planner(transport=lambda body: {'id': 'r', 'usage': usage, 'output': []}, ledger=ledger)
            one = (400 * 2. + 500 * .1 + 60 * 10.) / 1e6
            for step in (0, 8):
                planner.step = step
                planner.ask({}, parse=L.reply_calls)
            planner.step = 16
            with self.assertRaises(llm.BudgetSpent):
                planner.ask({}, parse=L.reply_calls)
            lines = [json.loads(line) for line in ledger.path.read_text().splitlines()]
            self.assertEqual((len(lines), lines[0]['step'], lines[1]['step']), (2, 0, 8))
            self.assertAlmostEqual(lines[-1]['total_usd'], 2 * one, places=6)

    def test_the_key_comes_from_the_environment_or_a_file_it_names(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict('os.environ', {}, clear=True):
            with self.assertRaises(RuntimeError):
                llm.api_key()
            (Path(root) / 'key').write_text('sk-file\n')
            with mock.patch.dict('os.environ', {'OPENAI_API_KEY_FILE': str(Path(root) / 'key')}):
                self.assertEqual(llm.api_key(), 'sk-file')
                with mock.patch.dict('os.environ', {'OPENAI_API_KEY': 'sk-env'}):
                    self.assertEqual(llm.api_key(), 'sk-env')


class Retry(unittest.TestCase):
    def ask(self, transport):
        planner = L.Planner(transport=transport, patience=4)
        return planner, planner.ask({}, parse=L.reply_calls)

    def test_a_rate_limit_is_waited_out(self):
        calls = []

        def transport(body):
            calls.append(1)
            if len(calls) < 3:
                raise llm.ApiError(429, 'Rate limit reached for requests', retry_after=7.)
            return {'id': 'r', 'output': [{'type': 'function_call', 'call_id': 'c', 'name': 'wait', 'arguments': '{}'}]}
        with mock.patch('time.sleep') as sleep:
            planner, (got, record) = self.ask(transport)
        self.assertEqual((got[0][1]['tool'], len(calls), record['attempts'], planner.response), ('wait', 3, 3, 'r'))
        self.assertTrue(all(c.args[0] >= 7. for c in sleep.call_args_list))

    def test_a_refused_request_is_not_repeated_and_a_lost_quota_ends_the_calls(self):
        calls = []

        def refused(body):
            calls.append(1)
            raise llm.ApiError(400, 'Invalid image')
        with mock.patch('time.sleep'):
            _, (got, record) = self.ask(refused)
        self.assertEqual((got, len(calls)), (None, 1))
        self.assertIn('Invalid image', record['error'])

        def broke(body):
            raise llm.ApiError(429, 'You exceeded your current quota (insufficient_quota)')
        with self.assertRaises(llm.BudgetSpent):
            self.ask(broke)

    def test_network_trouble_is_retried_up_to_patience(self):
        def down(body):
            raise TimeoutError('timed out')
        with mock.patch('time.sleep'):
            _, (got, record) = self.ask(down)
        self.assertEqual((got, record['attempts']), (None, 4))


class CommandLine(unittest.TestCase):
    @staticmethod
    def wrap(flags, output='/nonexistent-output'):
        parser = argparse.ArgumentParser()
        parser.add_argument('--output', default=output)
        cli.add_arguments(parser)
        args = parser.parse_args(flags.split())
        return args, cli.wrap_policy(Policy(), args)

    def test_without_a_method_the_policy_runs_alone(self):
        _, policy = self.wrap('')
        self.assertIsInstance(policy, Policy)

    def test_each_method_by_name_with_its_model_and_effort(self):
        for name in ('trip', 'agentic'):
            _, agent = self.wrap(f'--method {name} --dry-run --agent-model another-model --agent-effort high --episode-usd 0.4')
            self.assertEqual((agent.config.name, agent.planner.model, agent.planner.effort, agent.episode_usd),
                             (name, 'another-model', 'high', .4))
        with self.assertRaises(SystemExit):
            self.wrap('--method no-such-method')

    def test_an_unpriced_model_is_refused_but_in_a_dry_run(self):
        with self.assertRaises(SystemExit) as got:
            self.wrap('--method trip --agent-model another-model --budget-usd 0.5')
        self.assertIn('not priced in trip.llm.PRICES', str(got.exception))
        self.wrap('--method trip --agent-model another-model --dry-run')

    def test_an_output_of_rows_of_another_method_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            row = lambda agent: json.dumps({'scene': 's', 'success': False, **({cli.ROW_KEY: agent} if agent else {})})  # noqa: E731
            (Path(root) / 'run.json').write_text('{}')
            (Path(root) / 'a.json').write_text(row({'method': 'trip', 'version': M.Trip.version}))
            self.wrap('--method trip --dry-run', output=root)                  # its own: resumed
            for other in ({'method': 'trip'}, {'method': 'agentic', 'version': M.Agentic.version}, None):
                (Path(root) / 'b.json').write_text(row(other))
                with self.assertRaises(SystemExit) as got:
                    self.wrap('--method trip --dry-run', output=root)
                self.assertIn('give a new --output', str(got.exception))

    def test_a_dry_run_keeps_no_ledger_and_a_paid_run_writes_one_under_the_output(self):
        _, agent = self.wrap('--method agentic --dry-run')
        self.assertIsNone(agent.planner.ledger)
        with tempfile.TemporaryDirectory() as root:
            _, agent = self.wrap('--method trip --budget-usd 2', output=root)
            self.assertEqual((agent.planner.ledger.path, agent.planner.ledger.budget), (Path(root) / 'ledger.jsonl', 2.))


if __name__ == '__main__':
    unittest.main()
