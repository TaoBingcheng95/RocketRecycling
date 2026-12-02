"""
python train.py --cfg cfg/default.yaml --save-dir ckpts --threads 1
"""
from pathlib import Path
import argparse
import csv
import random
import time
from datetime import datetime
import yaml
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.tensorboard import SummaryWriter

from src.rocket import Rocket, REWARD_VERSION
from src.policy import ActorCritic
from src.utils import resolve_device, check_state_scale

# 单局记录列：Episode/Reward + 终态物理量（×state_scale 还原：位置/速度 m、
# 角度 rad、StepId 步数）+ 终局标志（0/1，三者互斥）
CSV_HEADER = ['Episode', 'Reward',
              'X', 'Y', 'Vx', 'Vy', 'Theta', 'Vtheta', 'StepId', 'Phi',
              'Crash', 'Landing', 'Timeout']


def load_rewards_csv(csv_path):
    """从 CSV 文件加载 (episode, reward) 记录，跳过表头，返回按 episode 排序的列表"""
    records = []
    if csv_path.exists():
        with open(csv_path, 'r', newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                if row == CSV_HEADER:
                    continue
                records.append((int(row[0]), float(row[1])))
    records.sort(key=lambda r: r[0])
    return records


def flush_rewards_csv(csv_path, records):
    """将新的单局记录追加写入 CSV 文件（文件不存在时先写表头）"""
    if not records:
        return
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_HEADER)
        writer.writerows(records)


def build_episode_record(env, state, episode, ep_reward):
    """组装单局 CSV 记录：Episode/Reward + 终态分量（×state_scale 还原物理量）+ 终局标志

    state 为归一化后的终态向量，乘回 state_scale 得到物理量：
    位置/速度 (m, m/s)、角度 (rad)、StepId (步数)、推力矢量角 (rad)；
    Crash/Landing/Timeout 取自 env 终局标志（0/1）
    """
    x, y, vx, vy, theta, vtheta, step_id, phi = \
        np.asarray(state, dtype=np.float64) * env.state_scale
    return (episode, float(ep_reward),
            x, y, vx, vy, theta, vtheta, step_id, phi,
            int(env.already_crash), int(env.already_landing), int(env.already_timeout))


def plot_reward_curve(rewards, out_path):
    """绘制训练回报曲线（raw + 50 点滑动平均）"""
    plt.figure()
    plt.plot(rewards, alpha=0.4, label="raw")
    if len(rewards) >= 50:
        ma = np.convolve(rewards, np.ones(50)/50, mode='valid')
        plt.plot(range(49, len(rewards)), ma, label="moving avg")
    plt.legend()
    plt.xlabel("Outer Episode (envs[0])")
    plt.ylabel("Total Reward")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def build_ckpt(net, env, episode, best_eval_return, train_config=None):
    """组装检查点：权重、优化器、调度器及续训兼容性信息"""
    ckpt_dict = {
        'episode_id': episode,
        'model_G_state_dict': net.state_dict(),
        'optimizer': net.optimizer.state_dict(),
        # state_scale 用于续训/推理时的归一化兼容性校验
        'state_scale': env.state_scale.tolist(),
        'reward_version': REWARD_VERSION,
        'best_eval_return': best_eval_return
    }
    if train_config is not None:
        ckpt_dict['train_config'] = train_config
    if net.scheduler is not None:
        ckpt_dict['scheduler'] = net.scheduler.state_dict()
    return ckpt_dict


def validate_resume(ckpt_dict, train_config, start_episode):
    """校验续训区间、奖励版本和会改变优化轨迹的关键配置。"""
    max_episode = train_config['max_episode']
    if start_episode >= max_episode:
        raise RuntimeError(
            f"续训区间为空：checkpoint 已完成至 episode {start_episode - 1}，"
            f"当前 max_episode={max_episode}。请使用匹配的 cfg，或从头开始新训练。")

    saved_version = ckpt_dict.get('reward_version')
    if saved_version is None:
        print("  [提示] 旧检查点无 reward_version，无法校验奖励/终态语义版本")
    elif saved_version != REWARD_VERSION:
        raise RuntimeError(
            f"奖励/终态语义版本不一致：checkpoint={saved_version}，当前={REWARD_VERSION}。"
            "请使用匹配版本的 cfg/代码，或从头重新训练。")

    saved_config = ckpt_dict.get('train_config')
    if saved_config is None:
        print("  [提示] 旧检查点无 train_config，无法校验学习率、n_envs 等续训配置；"
              "仅已完成区间与奖励版本校验")
        return

    keys = ('max_episode', 'max_steps', 'n_envs', 'rollout_mode', 'gamma',
            'vf_coef', 'ent_coef', 'normalize_advantage', 'lr',
            'warmup_epochs', 'min_lr_ratio', 'x_weight')
    # 新增的旋钮在旧 ckpt / 旧 cfg 里可能缺键：缺省取其默认值而不是 None，
    # 否则「新增一个配置键」会把所有历史 run 的续训一并判死。
    # x_weight 缺省 0.1，即 _reward() 横向塑形项的权重；ckpt 与当前值不一致仍会被拦。
    legacy_defaults = {'x_weight': 0.1}

    def effective(config, key):
        return config.get(key, legacy_defaults.get(key))

    mismatches = [(key, effective(saved_config, key), effective(train_config, key))
                  for key in keys
                  if effective(saved_config, key) != effective(train_config, key)]
    if mismatches:
        details = '; '.join(f'{key}: ckpt={old!r}, current={new!r}'
                            for key, old, new in mismatches)
        raise RuntimeError(
            "续训配置与 checkpoint 不一致，继续会改变优化轨迹：" + details +
            "。请使用原 cfg/CLI 覆盖参数，或从头开始新训练。")
    print("  [校验] 续训配置与 checkpoint 一致")


def summarize_rollout_metrics(ep_bufs):
    """汇总各环境回报/步数；CSV 与主曲线统一使用 envs[0]。"""
    rewards = [float(np.sum(r_buf)) for r_buf, *_ in ep_bufs]
    steps = [len(r_buf) for r_buf, *_ in ep_bufs]
    return {
        'reward_env0': rewards[0],
        'reward_env_mean': float(np.mean(rewards)),
        'reward_env_std': float(np.std(rewards)),
        'steps_env0': steps[0],
        'steps_env_mean': float(np.mean(steps)),
        'steps_total': int(sum(steps)),
    }


@torch.no_grad()
def evaluate(net, env, n_episodes, max_steps):
    """deterministic 评估，返回 (平均回报, 着陆率)，作为 best.pt 的选择依据

    为何不用训练回报：训练局的回报含探索噪声（get_action 默认分支为策略分布的
    multinomial 随机采样），用它挑 best 会挑到「运气好的一局」而非最好的策略。

    评估会消耗 env.reset() 的随机数，故进入前快照、退出时复原三套 RNG，
    保证评估不会挤掉后续训练局的初始状态（deterministic 分支不采样，
    因此不涉及 device 端 RNG，只需管 CPU）。
    """
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        returns, landings = [], []
        for _ in range(n_episodes):
            state = env.reset()
            total = 0.0
            for _ in range(max_steps):
                action, *_ = net.get_action(state, deterministic=True)
                state, reward, done = env.step(action)
                total += reward
                if done:
                    break
            returns.append(total)
            landings.append(1.0 if env.already_landing else 0.0)
        return float(np.mean(returns)), float(np.mean(landings))
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(torch_rng)


def load_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='cfg/default.yaml', help='配置文件路径')
    parser.add_argument('--save-dir', default='ckpts', help='保存目录')
    parser.add_argument('--resume', action='store_true', help='是否从上次中断续训')
    parser.add_argument('--device', default='cpu',
                        help='训练设备：cpu（默认，数值路径可复现）/ cuda / mps / auto（cuda>mps>cpu，与 inference 同优先级）')
    parser.add_argument('--threads', type=int, default=0,
                        help='CPU 计算线程数（仅 cpu 生效），0=沿用 torch 默认')
    parser.add_argument('--n-envs', type=int, default=None,
                        help='每个 episode 并行的独立环境数，样本拼接后一次 update；'
                             '未传时读取 cfg train.n_envs（cfg 缺键时按 1）')
    parser.add_argument('--rollout-mode', default=None, choices=['sequential', 'batched'],
                        help='采样前向方式：sequential=逐环境 get_action；'
                             'batched=K 个 live env 堆一次 forward（仅 n_envs>1 生效）；'
                             '未传时读取 cfg train.rollout_mode（cfg 缺键时按 sequential）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子（python/numpy/torch 三套 RNG），默认 42；'
                             '不播种则轨迹不固定，可能抽中存活刷分的退化局；'
                             '传 -1 关闭播种；完整复现条件为默认 seed 42 + --threads 1')
    args = parser.parse_args()
    # -1 作为「不播种」哨兵值：RNG 不固定，每次轨迹独立抽签
    if args.seed == -1:
        args.seed = None
    return args



if __name__ == "__main__":

    args = load_args()
    
    #实验配置：默认 cfg/default.yaml，可传其他配置文件做对照实验
    cfg_path = Path(args.cfg)
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    print(f"[配置] {cfg_path}")

    # 解包为原变量名，主流程其余部分无需感知配置结构
    train_cfg, optim_cfg, scheduler_cfg = cfg['train'], cfg['optimizer'], cfg['scheduler']

    max_episode = train_cfg['max_episode']
    max_steps = train_cfg['max_steps']
    start_episode = train_cfg['start_episode']
    save_interval = train_cfg['save_interval']
    eval_episodes = train_cfg['eval_episodes']
    vf_coef = train_cfg['vf_coef']
    ent_coef = train_cfg['ent_coef']
    discount_gamma = train_cfg['gamma']
    # 优势归一化开关：False=不做归一化（当前默认），cfg 缺键时同样按 False
    normalize_advantage = train_cfg.get('normalize_advantage', False)
    total_epoch = train_cfg['max_episode']

    # 并行环境数与采样前向方式：优先取 CLI，未传时回落 cfg（cfg 缺键按 1/sequential）；
    # 当前 default.yaml 为 K=2 / batched / max_episode=25000。
    n_envs = args.n_envs if args.n_envs is not None else int(train_cfg.get('n_envs', 1))
    if n_envs < 1:
        raise ValueError('n_envs 需 >= 1')
    rollout_mode = (args.rollout_mode if args.rollout_mode is not None
                    else str(train_cfg.get('rollout_mode', 'sequential')))
    # 仅当 batched 且 n_envs>1 才走批量前向，否则走逐环境顺序前向
    batched = (rollout_mode == 'batched' and n_envs > 1)

    lr = optim_cfg['lr']

    warmup_epochs = scheduler_cfg['warmup_epochs']
    min_lr_ratio = scheduler_cfg['min_lr_ratio']
    # 横向稠密奖励权重（_reward 的 x 通道塑形项）：缺 reward 段或缺键均按 0.1
    x_weight = float((cfg.get('reward') or {}).get('x_weight', 0.1))
    train_config = {
        'max_episode': max_episode,
        'max_steps': max_steps,
        'n_envs': n_envs,
        'rollout_mode': rollout_mode,
        'gamma': discount_gamma,
        'vf_coef': vf_coef,
        'ent_coef': ent_coef,
        'normalize_advantage': normalize_advantage,
        'lr': lr,
        'warmup_epochs': warmup_epochs,
        'min_lr_ratio': min_lr_ratio,
        'x_weight': x_weight,
        'seed': args.seed,
    }

    # 实验复现：默认 seed=42 统一播种三套 RNG，--seed -1 关闭。
    # 播种须先于 env/net 创建（初始化也消耗 RNG）；evaluate() 已在进出时快照复原
    # 三套 RNG，定期评估不会扰动后续训练局的初始状态。
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    if args.threads > 0 and device.type == 'cpu':
        torch.set_num_threads(args.threads)
    print(f"[配置] 设备: {device} | 每 episode 环境数: {n_envs}"
          f" | rollout_mode: {rollout_mode}（batched={batched}）"
          f" | x_weight: {x_weight}"
          f" | 种子: {args.seed if args.seed is not None else '未设置'}")
    # x_weight 只进 _reward 的塑形项、不进 step() 动力学，因此 ms/env-step 不随它变化
    envs = [Rocket(max_steps=max_steps, x_weight=x_weight) for _ in range(n_envs)]
    env = envs[0]  # 代表环境：state/action 维度、state_scale 还原 CSV 均与之一致
    net = ActorCritic(input_dim=env.state_dims,
                      output_dim=env.action_dims,
                      lr=lr,
                      total_epoch=total_epoch,
                      warmup_epochs=warmup_epochs, 
                      min_lr_ratio=min_lr_ratio)
    net.to(device)

    save_dir = Path(args.save_dir)
    resume = args.resume
    if resume:
        ckpt_folder = save_dir # / resume_path.parent.name
    else:
        dt = datetime.now().strftime("%Y%m%d%H%M%S")
        ckpt_folder = save_dir / dt
    # parents=True：--save-dir 指向不存在的父目录时一并创建
    ckpt_folder.mkdir(parents=True, exist_ok=True)
    print(f"[配置] 保存目录: {ckpt_folder}")
    rewards_csv = ckpt_folder / "rewards.csv"
    REWARDS = []

    # 加载 latest_model，否则重新开始训练（暂不考虑加载best_model）
    best_model_path = ckpt_folder / "best.pt"
    latest_path = ckpt_folder / "latest.pt"
    resume_path = latest_path if latest_path.exists() else None
    best_eval_return = float('-inf')

    if resume_path:
        ckpt_dict = torch.load(resume_path, map_location='cpu', weights_only=True)
        # 先校验归一化尺度、续训区间和关键配置，再加载权重/优化器，避免静默空跑或轨迹漂移
        check_state_scale(ckpt_dict, env, resume_path.name)
        start_episode = ckpt_dict.get("episode_id", 0) + 1
        validate_resume(ckpt_dict, train_config, start_episode)
        net.load_state_dict(ckpt_dict["model_G_state_dict"], strict=True)

        # 恢复优化器状态
        if "optimizer" in ckpt_dict:
            net.optimizer.load_state_dict(ckpt_dict["optimizer"])
        else:
            print("  [提示] 检查点无 optimizer 状态")
        
        # 恢复调度器状态（保留学习率进度）；旧检查点无此键时快进到当前 episode，避免重新 warmup
        if net.scheduler is None:
            print("  [提示] 检查点无 scheduler 状态，当前网络未配置调度器，跳过恢复")
        else:
            if "scheduler" in ckpt_dict:
                net.scheduler.load_state_dict(ckpt_dict["scheduler"])
            else:
                net.scheduler.last_epoch = start_episode - 1
                net.scheduler.step()
                print(f"  [提示] 检查点无 scheduler 状态，已快进至 episode {start_episode}")

        # best 阈值随检查点走
        best_eval_return = ckpt_dict.get('best_eval_return', float('-inf'))

        # 从 CSV 恢复 REWARDS（仅保留已保存轮次的记录）
        csv_records = load_rewards_csv(rewards_csv)
        REWARDS = [r for ep, r in csv_records if ep < start_episode]
        print(f"从 {resume_path.name} 恢复，起始 episode: {start_episode}，已加载 {len(REWARDS)} 条奖励记录, best_eval_return: {best_eval_return:.3f}")

    # TensorBoard 日志目录随 ckpt 目录走，续训时 episode 编号连续，
    # 曲线（x 轴为 episode）自然衔接，历史记录无需重放
    writer = SummaryWriter(log_dir=ckpt_folder / "runs")

    # 训练循环
    reward_buffer = []  # 两次保存之间的奖励缓冲
    last_completed = start_episode - 1  # 最后一个训练完整的 episode，供中断落盘使用
    # 墙钟计时：total_seconds 只累加 rollout+update 段（批量前向的作用域，不含 eval）
    total_seconds = 0.0
    total_env_steps = 0
    try:
        for episode in range(start_episode, max_episode):
            # 多环境采样：n_envs 个独立环境各自 rollout（episode 内并行、episode 间串行），
            # 轨迹按环境分组后一次性 update；max_episode 的含义是「更新批次数」。
            # batched 把各 live env 的 state 堆成一次 forward（见下），sequential 逐环境前向。
            # 调整 K 时须按 50000/K 同步 max_episode，保持 env-episode 数据预算与 lr 退火曲线对齐。
            states = [e.reset() for e in envs]
            live = [True] * len(envs)
            ep_bufs = [([], [], [], []) for _ in envs]  # 每环境独立轨迹：变长互不影响
            probs_list = []
            final_states = [None] * len(envs)
            t_roll = time.perf_counter()  # 墙钟计时起点：rollout+update 段
            for _ in range(max_steps):
                if not any(live):
                    break
                if batched:
                    # 把本步所有 live env 的 state 堆一次 forward + 一次 batched multinomial
                    idx = [i for i, alive in enumerate(live) if alive]
                    acts, lps, vls, prs = net.get_actions([states[i] for i in idx])
                    for j, i in enumerate(idx):
                        states[i], reward, done = envs[i].step(acts[j])
                        r_buf, lp_buf, v_buf, m_buf = ep_bufs[i]
                        r_buf.append(reward)
                        lp_buf.append(lps[j])
                        v_buf.append(vls[j])
                        m_buf.append(1 - done)
                        probs_list.append(prs[j])
                        if done:
                            live[i] = False
                            final_states[i] = states[i]
                else:
                    for i, e in enumerate(envs):
                        if not live[i]:
                            continue
                        action, log_prob, value, probs = net.get_action(states[i])
                        states[i], reward, done = e.step(action)
                        r_buf, lp_buf, v_buf, m_buf = ep_bufs[i]
                        r_buf.append(reward)
                        lp_buf.append(log_prob)
                        v_buf.append(value)
                        m_buf.append(1 - done)
                        probs_list.append(probs)
                        if done:
                            live[i] = False
                            final_states[i] = states[i]

            actor_loss, critic_loss, ac_loss, grad_metrics, obs_metrics = net.update(
                ep_bufs, probs_list,
                gamma=discount_gamma,
                vf_coef=vf_coef,
                ent_coef=ent_coef,
                normalize_advantage=normalize_advantage)
            dt_roll = time.perf_counter() - t_roll
            metrics = summarize_rollout_metrics(ep_bufs)
            n_steps_this_ep = metrics['steps_total']
            total_seconds += dt_roll
            total_env_steps += n_steps_this_ep
            # 在模型中启用学习率调度器
            net.scheduler.step() # 每 episode 一步：warmup 后按 cfg 的 min_lr_ratio 余弦退火（当前 1%）

            # CSV、reward_curve 和 reward_ma50 统一记录 envs[0]，续训可从 CSV 完整恢复同口径历史。
            # 其余环境只额外写入 mean/std 观测，不改变训练样本或梯度。
            ep_reward = metrics['reward_env0']
            REWARDS.append(ep_reward)
            reward_buffer.append(build_episode_record(envs[0], final_states[0], episode, ep_reward))
            last_completed = episode

            # TensorBoard：reward 系列统一为 envs[0]；train/steps 保留总 env-step 语义，
            # 供 ablation.tb_performance 计算 ms/env-step，单局步数另用 steps_env0。
            writer.add_scalar("train/reward", ep_reward, global_step=episode)
            writer.add_scalar("train/reward_env_mean", metrics['reward_env_mean'], global_step=episode)
            writer.add_scalar("train/reward_env_std", metrics['reward_env_std'], global_step=episode)
            if len(REWARDS) >= 50:
                reward_ma50 = float(np.mean(REWARDS[-50:]))
                writer.add_scalar("train/reward_env0_ma50", reward_ma50, global_step=episode)
                writer.add_scalar("train/reward_ma50", reward_ma50, global_step=episode)
            writer.add_scalar("train/steps", n_steps_this_ep, global_step=episode)
            writer.add_scalar("train/steps_env0", metrics['steps_env0'], global_step=episode)
            writer.add_scalar("train/steps_env_mean", metrics['steps_env_mean'], global_step=episode)
            # 墙钟：累计 rollout+update 秒数与每 env-step 毫秒（随进度看趋势，benchmark 直读）
            writer.add_scalar("train/wallclock_s", total_seconds, global_step=episode)
            writer.add_scalar("train/ms_per_env_step",
                              dt_roll / max(1, n_steps_this_ep) * 1000.0, global_step=episode)
            writer.add_scalar("loss/actor", actor_loss, global_step=episode)
            writer.add_scalar("loss/critic", critic_loss, global_step=episode)
            writer.add_scalar("loss/total", ac_loss, global_step=episode)
            # 纯观测（不参与训练）：熵与优势量级读数，见 doc/ablation_and_training_optimization.md
            for name, value in obs_metrics.items():
                writer.add_scalar(f"train/{name}", value, global_step=episode)
            for name, value in grad_metrics.items():
                writer.add_scalar(f"grad/{name}", value, global_step=episode)
            if grad_metrics["actor_nonfinite_count"] or grad_metrics["critic_nonfinite_count"]:
                print(f"[警告] episode {episode} 梯度含 NaN/Inf："
                      f"Actor={grad_metrics['actor_nonfinite_count']}，"
                      f"Critic={grad_metrics['critic_nonfinite_count']}；"
                      "原始统计值已写入 TensorBoard，未替换异常梯度。")

            # 定期保存与可视化
            if episode % save_interval == 0 and episode > 0:

                print('episode id: %d, envs[0] reward: %8.3f'% (episode, ep_reward))

                # 将缓冲的奖励追加写入 CSV
                flush_rewards_csv(rewards_csv, reward_buffer)
                reward_buffer = []

                # 记录当前学习率（warmup+余弦退火，随 episode 变化）
                writer.add_scalar("train/lr", net.optimizer.param_groups[0]["lr"], global_step=episode)

                eval_return, eval_land = evaluate(net, env, eval_episodes, max_steps)
                writer.add_scalar("eval/return", eval_return, global_step=episode)
                writer.add_scalar("eval/landing_rate", eval_land, global_step=episode)
                # best 依据 deterministic 评估回报，而非带探索的单局训练回报
                improved = eval_return > best_eval_return
                if improved:
                    best_eval_return = eval_return

                # 组装检查点：权重 + 优化器 + 调度器 + 归一化尺度 + best 阈值（便于无损续训）
                ckpt = build_ckpt(net, env, episode, best_eval_return, train_config)
                # 保存 latest（始终覆盖）
                torch.save(ckpt, latest_path)
                if improved:
                    torch.save(ckpt, best_model_path)

                out_path = ckpt_folder / f"reward_curve.png" # reward_{episode:06d}
                plot_reward_curve(REWARDS, out_path)

    except KeyboardInterrupt:
        print(f"\n[中断] 收到 Ctrl-C，训练停在 episode {last_completed}，正在落盘…")
    finally:
        # 补齐最后一次 save_interval 之后的数据：中断时最多只丢当前这一局的奖励记录与权重进度
        if reward_buffer:
            flush_rewards_csv(rewards_csv, reward_buffer)
            torch.save(build_ckpt(net, env, last_completed, best_eval_return, train_config), latest_path)
            print(f"[落盘] 已补写 {len(reward_buffer)} 条奖励记录并更新 latest.pt"
                  f"（episode {last_completed}）")
        # 关闭 writer（内部会先 flush），保证中断时事件文件完整落盘
        writer.close()
        # 墙钟汇总：一行总墙钟与总 env-episode、平均 ms/env-step，供 benchmark 直接读取
        n_outer_done = max(0, last_completed - start_episode + 1)
        avg_ms = total_seconds / total_env_steps * 1000.0 if total_env_steps else 0.0
        print(f"[墙钟] rollout+update 总耗时 {total_seconds:.2f}s | "
              f"外层 episode {n_outer_done} | env-episode {n_outer_done * n_envs} | "
              f"env-steps {total_env_steps} | 平均 {avg_ms:.4f} ms/env-step "
              f"(rollout_mode={rollout_mode}, n_envs={n_envs})")
