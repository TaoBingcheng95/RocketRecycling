import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ablation import load_rewards, tb_performance
from src.policy import ActorCritic
from src.rocket import REWARD_VERSION, Rocket
from train import CSV_HEADER, build_ckpt, build_episode_record, flush_rewards_csv


ROOT = Path(__file__).resolve().parents[1]


class TrainSmokeTests(unittest.TestCase):
    def run_case(self, n_envs, rollout_mode):
        with tempfile.TemporaryDirectory(prefix='rocket_safe_fixes_') as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / 'smoke.yaml'
            save_root = tmp_path / 'runs'
            cfg = {
                'train': {
                    'max_episode': 3,
                    'max_steps': 15,
                    'start_episode': 0,
                    'save_interval': 2,
                    'eval_episodes': 1,
                    'vf_coef': 0.5,
                    'ent_coef': 0.01,
                    'normalize_advantage': False,
                    'gamma': 0.999,
                    'n_envs': n_envs,
                    'rollout_mode': rollout_mode,
                },
                'optimizer': {'lr': 2.0e-4},
                'scheduler': {'warmup_epochs': 1, 'min_lr_ratio': 0.01},
            }
            with open(cfg_path, 'w', encoding='utf-8') as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            cmd = [
                sys.executable, str(ROOT / 'train.py'),
                '--cfg', str(cfg_path), '--save-dir', str(save_root),
                '--n-envs', str(n_envs), '--rollout-mode', rollout_mode,
                '--seed', '42', '--threads', '1', '--device', 'cpu',
            ]
            env = {**os.environ, 'MPLBACKEND': 'Agg'}
            result = subprocess.run(
                cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            run_dirs = [p for p in save_root.iterdir() if p.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            run_dir = run_dirs[0]
            for name in ('latest.pt', 'best.pt', 'rewards.csv', 'reward_curve.png'):
                self.assertTrue((run_dir / name).exists(), name)

            with open(run_dir / 'rewards.csv', newline='', encoding='utf-8') as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(rows[0]), 13)
            data_rows = rows[1:]
            self.assertEqual([int(row[0]) for row in data_rows], [0, 1, 2])
            for row in data_rows:
                self.assertTrue(np.isfinite(float(row[1])))
                self.assertEqual(sum(int(row[i]) for i in (10, 11, 12)), 1)

            checkpoint = torch.load(
                run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['episode_id'], 2)
            self.assertEqual(checkpoint['reward_version'], REWARD_VERSION)
            self.assertEqual(checkpoint['train_config']['n_envs'], n_envs)
            self.assertEqual(checkpoint['train_config']['rollout_mode'], rollout_mode)

            accumulator = EventAccumulator(
                str(run_dir / 'runs'), size_guidance={'scalars': 0})
            accumulator.Reload()
            tags = accumulator.Tags()['scalars']
            for tag in ('train/reward', 'train/reward_env_mean',
                        'train/reward_env_std', 'train/steps',
                        'train/steps_env0', 'train/steps_env_mean'):
                self.assertIn(tag, tags)

            rewards = [s.value for s in accumulator.Scalars('train/reward')]
            steps_env0 = [int(round(s.value)) for s in accumulator.Scalars('train/steps_env0')]
            csv_rewards = [float(row[1]) for row in data_rows]
            csv_steps = [int(round(float(row[8]))) for row in data_rows]
            np.testing.assert_allclose(rewards, csv_rewards, rtol=0.0, atol=1e-6)
            self.assertEqual(steps_env0, csv_steps)

            perf = tb_performance(run_dir)
            self.assertGreater(perf['env_steps'], 0)
            self.assertGreater(perf['ms_per_env_step'], 0.0)
            self.assertEqual(len(load_rewards(run_dir)['ep']), 3)

            resume_cmd = [
                sys.executable, str(ROOT / 'train.py'),
                '--cfg', str(cfg_path), '--save-dir', str(run_dir), '--resume',
                '--n-envs', str(n_envs), '--rollout-mode', rollout_mode,
                '--seed', '42', '--threads', '1', '--device', 'cpu',
            ]
            resumed = subprocess.run(
                resume_cmd, cwd=ROOT, env=env, capture_output=True,
                text=True, timeout=180)
            self.assertNotEqual(resumed.returncode, 0)
            self.assertIn('续训区间为空', resumed.stdout + resumed.stderr)

    def test_sequential_single_env_smoke(self):
        self.run_case(n_envs=1, rollout_mode='sequential')

    def test_batched_multi_env_smoke(self):
        self.run_case(n_envs=2, rollout_mode='batched')

    def test_matching_resume_continues_with_complete_env0_history(self):
        with tempfile.TemporaryDirectory(prefix='rocket_resume_') as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / 'resume.yaml'
            run_dir = tmp_path / 'run'
            run_dir.mkdir()
            cfg = {
                'train': {
                    'max_episode': 5,
                    'max_steps': 15,
                    'start_episode': 0,
                    'save_interval': 2,
                    'eval_episodes': 1,
                    'vf_coef': 0.5,
                    'ent_coef': 0.01,
                    'normalize_advantage': False,
                    'gamma': 0.999,
                    'n_envs': 2,
                    'rollout_mode': 'batched',
                },
                'optimizer': {'lr': 2.0e-4},
                'scheduler': {'warmup_epochs': 1, 'min_lr_ratio': 0.01},
            }
            with open(cfg_path, 'w', encoding='utf-8') as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            train_config = {
                'max_episode': 5, 'max_steps': 15, 'n_envs': 2,
                'rollout_mode': 'batched', 'gamma': 0.999,
                'vf_coef': 0.5, 'ent_coef': 0.01,
                'normalize_advantage': False, 'lr': 2.0e-4,
                'warmup_epochs': 1, 'min_lr_ratio': 0.01, 'seed': 42,
                # 上方临时 cfg 刻意不写 reward 段：train.py 应回落到 0.1（即历史 cfg 的行为）
                'x_weight': 0.1,
            }
            env = Rocket(max_steps=15)
            net = ActorCritic(
                input_dim=env.state_dims, output_dim=env.action_dims,
                lr=2.0e-4, total_epoch=5, warmup_epochs=1, min_lr_ratio=0.01)
            torch.save(
                build_ckpt(net, env, 2, float('-inf'), train_config),
                run_dir / 'latest.pt')
            history = []
            for episode in range(3):
                env.reset()
                env.step(0)
                history.append(build_episode_record(
                    env, env._flatten(env.state), episode, float(episode + 1)))
            flush_rewards_csv(run_dir / 'rewards.csv', history)

            cmd = [
                sys.executable, str(ROOT / 'train.py'),
                '--cfg', str(cfg_path), '--save-dir', str(run_dir), '--resume',
                '--n-envs', '2', '--rollout-mode', 'batched',
                '--seed', '42', '--threads', '1', '--device', 'cpu',
            ]
            result = subprocess.run(
                cmd, cwd=ROOT, env={**os.environ, 'MPLBACKEND': 'Agg'},
                capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('起始 episode: 3', result.stdout)

            with open(run_dir / 'rewards.csv', newline='', encoding='utf-8') as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], CSV_HEADER)
            self.assertEqual([int(row[0]) for row in rows[1:]], [0, 1, 2, 3, 4])
            self.assertEqual([float(row[1]) for row in rows[1:4]], [1.0, 2.0, 3.0])
            checkpoint = torch.load(
                run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['episode_id'], 4)
            self.assertEqual(checkpoint['train_config'], train_config)
            self.assertTrue((run_dir / 'reward_curve.png').exists())


if __name__ == '__main__':
    unittest.main()
