import random
import unittest

import numpy as np

from src.rocket import REWARD_VERSION, Rocket


class RocketStateRewardTests(unittest.TestCase):
    def setUp(self):
        self.env = Rocket(max_steps=800)

    def make_state(self, **overrides):
        state = {
            'x': 0.0,
            'y': self.env.H / 2.0,
            'vx': 0.0,
            'vy': 0.0,
            'theta': 0.0,
            'vtheta': 0.0,
            'phi': 0.0,
            'f': 0.0,
            'step_id': 0,
        }
        state.update(overrides)
        return state

    def test_landing_and_crash_thresholds_are_complementary(self):
        safe = self.make_state(
            vx=0.0, vy=14.999, x=49.999,
            theta=np.deg2rad(9.999), vtheta=np.deg2rad(9.999))
        self.assertTrue(self.env._is_landed(safe))
        self.assertFalse(self.env._is_crashed(safe))

        boundary_cases = [
            {'vy': 15.0},
            {'x': 50.0},
            {'theta': np.deg2rad(10.0)},
            {'vtheta': np.deg2rad(10.0)},
        ]
        for overrides in boundary_cases:
            with self.subTest(overrides=overrides):
                state = self.make_state(**overrides)
                self.assertFalse(self.env._is_landed(state))
                self.assertTrue(self.env._is_crashed(state))

    def test_unwrapped_theta_keeps_current_baseline_semantics(self):
        upright = self.make_state(theta=0.0)
        one_turn = self.make_state(theta=2.0 * np.pi)
        self.assertTrue(self.env._is_landed(upright))
        self.assertFalse(self.env._is_landed(one_turn))
        self.assertTrue(self.env._is_crashed(one_turn))
        self.assertGreater(self.env._reward(upright), self.env._reward(one_turn))

    def test_base_reward_can_be_negative(self):
        state = self.make_state(
            x=299.0, y=544.0, theta=np.deg2rad(91.0), vy=-50.0)
        self.assertLess(self.env._reward(state), 0.0)

    def test_last_step_landing_reward_is_not_zeroed(self):
        state = self.make_state()
        self.env.step_id = self.env.max_steps
        self.env.already_landing = True
        self.assertAlmostEqual(self.env._reward(state), 6.0)

    def test_initial_state_normalization_matches_current_scale(self):
        obs = self.env._flatten(self.env._random_state())
        self.assertEqual(obs.shape, (8,))
        self.assertAlmostEqual(float(obs[1]), 1.7)
        self.assertLessEqual(abs(float(obs[0])), 0.5)
        self.assertGreaterEqual(REWARD_VERSION, 1)

    def test_random_rollouts_are_finite_and_end_with_one_terminal_flag(self):
        random.seed(7)
        for _ in range(5):
            obs = self.env.reset()
            done = False
            total = 0.0
            for _ in range(self.env.max_steps):
                action = random.randrange(self.env.action_dims)
                obs, reward, done = self.env.step(action)
                self.assertTrue(np.isfinite(obs).all())
                self.assertTrue(np.isfinite(reward))
                total += reward
                if done:
                    break
            self.assertTrue(done)
            self.assertTrue(np.isfinite(total))
            self.assertEqual(
                int(self.env.already_crash)
                + int(self.env.already_landing)
                + int(self.env.already_timeout),
                1)


class XWeightShapingTests(unittest.TestCase):
    """doc §9.3 的等价性与单调性回归：x_weight 必须是纯参数化，默认口径逐位不变"""

    @staticmethod
    def legacy_reward(env, state):
        """改动前的 _reward() 实现（x 通道为字面量 0.1），逐字拷贝作为参照"""
        x_range = env.x_max - env.x_min
        y_range = env.y_max - env.y_min
        dist_normx = 2*abs(state['x'] - env.target_x) / x_range
        dist_normy = 2*abs(state['y'] - env.target_y) / y_range
        dist_reward = 0.1*(1.0 - dist_normx) + 0.05*(1.0-dist_normy)
        theta = state['theta']
        if abs(theta) <= np.pi / 6.0:
            pose_reward = 0.1
        else:
            pose_reward = abs(theta) / (0.5*np.pi)
            pose_reward = 0.1 * (1.0 - pose_reward)
        reward = dist_reward + pose_reward
        v = np.hypot(state['vx'], state['vy'])
        remain = max(env.max_steps - env.step_id, 1)
        if env.already_crash or env.already_timeout:
            reward = (reward + 5*np.exp(-1*v/10.)) * remain
        if env.already_landing:
            reward = (   1.0 + 5*np.exp(-1*v/10.)) * remain
        return reward

    def base_state(self, **overrides):
        state = {
            'x': 0.0,
            'y': 25.0,          # = env.target_y（H/2）
            'vx': 0.0,
            'vy': 0.0,
            'theta': 0.0,
            'vtheta': 0.0,
            'phi': 0.0,
            'f': 0.0,
            'step_id': 0,
        }
        state.update(overrides)
        return state

    def set_terminal(self, env, flags):
        env.already_crash = 'crash' in flags
        env.already_landing = 'landing' in flags
        env.already_timeout = 'timeout' in flags

    def test_default_x_weight_matches_legacy_literal_bitwise(self):
        # §9.3-5 的穷举边界：|x| 跨靶区缘与值域缘、theta 跨姿态台阶、step_id 跨 remain 截断
        xs = [0.0, 49.999, 50.0, 150.0, 300.0, -49.999, -300.0]
        thetas = [np.deg2rad(t) for t in (0.0, 29.999, 30.0, 85.0, -85.0)]
        step_ids = [0, 799, 800, 801]
        terminals = [(), ('crash',), ('landing',), ('timeout',)]
        rng = random.Random(11)
        env_default = Rocket(max_steps=800)
        env_explicit = Rocket(max_steps=800, x_weight=0.1)
        self.assertEqual(env_default.x_weight, 0.1)

        cases = [(x, th, sid, term) for x in xs for th in thetas
                 for sid in step_ids for term in terminals]
        # 再叠 200 个非栅格随机态（x/theta/step_id/终态标志/vy 全随机）
        cases += [(rng.uniform(-300, 300), rng.uniform(-np.pi, np.pi),
                   rng.randrange(0, 900),
                   rng.choice([(), ('crash',), ('landing',), ('timeout',)]))
                  for _ in range(200)]
        for x, theta, step_id, term in cases:
            state = self.base_state(x=x, theta=theta, y=rng.uniform(-30, 570),
                                    vy=rng.choice([-50.0, -1.0, 0.0, 12.0]))
            for env in (env_default, env_explicit):
                env.step_id = step_id
                self.set_terminal(env, term)
                with self.subTest(x=x, theta=theta, step_id=step_id, terminal=term,
                                  x_weight=env.x_weight):
                    # assertEqual 而非 AlmostEqual：期望逐位相同，不是近似
                    self.assertEqual(env._reward(state), self.legacy_reward(env, state))

    def test_reward_strictly_decreases_with_abs_x(self):
        for w in (0.1, 0.3):
            env = Rocket(max_steps=800, x_weight=w)
            prev = None
            # 只用非终态：landing 分支整体不看 x（终态奖励只含 v 与 remain）
            for x in (0.0, 25.0, 50.0, 100.0, 150.0, 299.0):
                reward = env._reward(self.base_state(x=x, y=200.0,
                                                     theta=np.deg2rad(10.0)))
                if prev is not None:
                    with self.subTest(x_weight=w, x=x):
                        self.assertLess(reward, prev)
                prev = reward

    def test_lateral_gain_crosses_pose_step_with_margin_at_03(self):
        """§9.1 的量化断言：|x|=150 修回靶心的每步收益 = 0.5*x_weight（非「最小整数倍」，见 §9.1 订正）"""
        gains = {}
        for w in (0.1, 0.2, 0.3):
            env = Rocket(max_steps=800, x_weight=w)
            far = env._reward(self.base_state(x=150.0, theta=np.deg2rad(30.0)))
            near = env._reward(self.base_state(x=0.0, theta=np.deg2rad(30.0)))
            gains[w] = near - far
            self.assertAlmostEqual(gains[w], 0.5 * w, places=12)
        # 姿态台阶：|theta| 85° -> 30°（x 不变，只剩 pose_reward 差）
        ref = Rocket(max_steps=800, x_weight=0.3)
        pose_step = (ref._reward(self.base_state(theta=np.deg2rad(30.0)))
                     - ref._reward(self.base_state(theta=np.deg2rad(85.0))))
        # 85° 的 pose_reward = 0.1·(1−85/90) ≈ 0.00556，扶到 ≤30° 拿满 0.1 → 台阶 ≈ 0.0944
        self.assertAlmostEqual(pose_step, 0.1 - 0.1 * (1.0 - 85.0 / 90.0), places=12)
        self.assertLess(gains[0.1], pose_step)     # 立臂理由：默认权重下横向不如扶正划算
        self.assertGreater(gains[0.2], pose_step)  # 但 ×2 就已跨过 → 0.3 不是最小整数倍
        self.assertGreater(gains[0.3], 1.5 * pose_step)  # 0.3 的真实含义：留 ≥1.6× 余量


if __name__ == '__main__':
    unittest.main()
