import unittest

import numpy as np

from inference import run_inference_episode


class FakeNet:
    def __init__(self):
        self.deterministic_calls = []

    def get_action(self, state, deterministic=False):
        self.deterministic_calls.append(deterministic)
        return 0, None, None, None


class FakeEnv:
    def __init__(self, rewards, done_at=None):
        self.rewards = list(rewards)
        self.done_at = done_at or len(self.rewards)
        self.index = 0
        self.render_calls = 0

    def reset(self):
        self.index = 0
        return np.zeros(1, dtype=np.float32)

    def step(self, action):
        reward = self.rewards[self.index]
        self.index += 1
        done = self.index >= self.done_at
        return np.zeros(1, dtype=np.float32), reward, done

    def render(self, fig=None, ax=None, wait_time=0):
        self.render_calls += 1
        return 'fig', 'ax'


class InferenceRewardTests(unittest.TestCase):
    def test_returns_episode_total_and_terminal_reward(self):
        net = FakeNet()
        env = FakeEnv([1.0, 2.0, 3.0])
        total, terminal, fig, ax = run_inference_episode(net, env, max_steps=10)
        self.assertEqual(total, 6.0)
        self.assertEqual(terminal, 3.0)
        self.assertIsNone(fig)
        self.assertIsNone(ax)
        self.assertEqual(net.deterministic_calls, [True, True, True])

    def test_max_steps_truncates_episode_without_changing_reward_meaning(self):
        env = FakeEnv([1.0, 2.0, 100.0])
        total, terminal, _, _ = run_inference_episode(FakeNet(), env, max_steps=2)
        self.assertEqual(total, 3.0)
        self.assertEqual(terminal, 2.0)

    def test_render_path_returns_figure_and_axis(self):
        env = FakeEnv([2.0])
        _, _, fig, ax = run_inference_episode(
            FakeNet(), env, max_steps=1, render=True, wait_time=0)
        self.assertEqual((fig, ax), ('fig', 'ax'))
        self.assertEqual(env.render_calls, 1)


if __name__ == '__main__':
    unittest.main()
