import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np

from src.rocket import REWARD_VERSION, Rocket
from train import build_ckpt, summarize_rollout_metrics, validate_resume


class DummyNet:
    def __init__(self):
        self.optimizer = SimpleNamespace(state_dict=lambda: {'state': []})
        self.scheduler = None

    def state_dict(self):
        return {'weight': 1.0}


def resume_config(**overrides):
    config = {
        'max_episode': 100,
        'max_steps': 800,
        'n_envs': 4,
        'rollout_mode': 'batched',
        'gamma': 0.999,
        'vf_coef': 0.5,
        'ent_coef': 0.01,
        'normalize_advantage': False,
        'lr': 2.0e-4,
        'warmup_epochs': 500,
        'min_lr_ratio': 0.01,
        # 刻意不含 x_weight：本夹具兼作「F1 之前的历史 ckpt」，见
        # test_legacy_checkpoint_without_x_weight_still_resumes
        'seed': 42,
    }
    config.update(overrides)
    return config


class RolloutMetricTests(unittest.TestCase):
    def test_env0_and_aggregate_metrics_are_unambiguous(self):
        ep_bufs = [
            ([1.0, 2.0], [], [], []),
            ([4.0], [], [], []),
            ([2.0, 2.0, 2.0], [], [], []),
        ]
        metrics = summarize_rollout_metrics(ep_bufs)
        self.assertEqual(metrics['reward_env0'], 3.0)
        self.assertAlmostEqual(metrics['reward_env_mean'], 13.0 / 3.0)
        self.assertAlmostEqual(metrics['reward_env_std'], np.sqrt(14.0) / 3.0)
        self.assertEqual(metrics['steps_env0'], 2)
        self.assertEqual(metrics['steps_env_mean'], 2.0)
        self.assertEqual(metrics['steps_total'], 6)


class ResumeValidationTests(unittest.TestCase):
    def test_matching_config_is_accepted(self):
        config = resume_config()
        checkpoint = {
            'reward_version': REWARD_VERSION,
            'train_config': dict(config),
        }
        with contextlib.redirect_stdout(io.StringIO()):
            validate_resume(checkpoint, config, start_episode=10)

    def test_empty_resume_interval_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, '续训区间为空'):
            validate_resume({}, resume_config(), start_episode=100)

    def test_config_mismatch_is_rejected(self):
        config = resume_config()
        checkpoint = {
            'reward_version': REWARD_VERSION,
            'train_config': resume_config(n_envs=1, lr=5.0e-5),
        }
        with self.assertRaisesRegex(RuntimeError, 'n_envs.*lr'):
            validate_resume(checkpoint, config, start_episode=10)

    def test_x_weight_mismatch_is_rejected(self):
        """doc §9.3-3：拿 x_weight=0.1 训的 run 续训 0.3 会改变奖励口径，必须拦下"""
        checkpoint = {
            'reward_version': REWARD_VERSION,
            'train_config': resume_config(x_weight=0.1),
        }
        with self.assertRaisesRegex(RuntimeError, r'x_weight: ckpt=0\.1, current=0\.3'):
            validate_resume(checkpoint, resume_config(x_weight=0.3), start_episode=10)

    def test_legacy_checkpoint_without_x_weight_still_resumes(self):
        """历史 ckpt 无 x_weight 键：按其当时的字面量 0.1 比较，不得因新增旋钮一并判死"""
        legacy = resume_config()   # 无 x_weight 键，等价于 F1 之前存的 train_config
        checkpoint = {'reward_version': REWARD_VERSION, 'train_config': dict(legacy)}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            validate_resume(checkpoint, legacy, start_episode=10)
        self.assertIn('续训配置与 checkpoint 一致', out.getvalue())
        # 当前 cfg 显式写出 0.1 时，与无键旧 ckpt 仍等价
        with contextlib.redirect_stdout(io.StringIO()) as out:
            validate_resume(checkpoint, resume_config(x_weight=0.1), start_episode=10)
        self.assertIn('续训配置与 checkpoint 一致', out.getvalue())

    def test_reward_version_mismatch_is_rejected(self):
        config = resume_config()
        checkpoint = {
            'reward_version': REWARD_VERSION + 1,
            'train_config': dict(config),
        }
        with self.assertRaisesRegex(RuntimeError, '奖励/终态语义版本不一致'):
            validate_resume(checkpoint, config, start_episode=10)

    def test_legacy_checkpoint_without_config_gets_explicit_warning(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            validate_resume({}, resume_config(), start_episode=10)
        self.assertIn('旧检查点无 reward_version', output.getvalue())
        self.assertIn('旧检查点无 train_config', output.getvalue())

    def test_checkpoint_contains_reward_version_and_effective_config(self):
        config = resume_config()
        checkpoint = build_ckpt(
            DummyNet(), Rocket(max_steps=800), episode=9,
            best_eval_return=123.0, train_config=config)
        self.assertEqual(checkpoint['reward_version'], REWARD_VERSION)
        self.assertEqual(checkpoint['train_config'], config)
        self.assertEqual(checkpoint['episode_id'], 9)


if __name__ == '__main__':
    unittest.main()
