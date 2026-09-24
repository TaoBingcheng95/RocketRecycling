import csv
import random
import sys
from datetime import datetime
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.rocket import Rocket
from src.policy import ActorCritic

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
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def build_ckpt(net, env, episode, best_eval_return):
    """组装检查点：权重 + 优化器 + 调度器 + 归一化尺度 + best 选择依据"""
    ckpt_dict = {
        'episode_id': episode,
        'model_G_state_dict': net.state_dict(),
        'optimizer': net.optimizer.state_dict(),
        # state_scale 用于续训/推理时的归一化兼容性校验
        'state_scale': env.state_scale.tolist(),
        'best_eval_return': best_eval_return
    }
    if net.scheduler is not None:
        ckpt_dict['scheduler'] = net.scheduler.state_dict()
    return ckpt_dict


@torch.no_grad()
def evaluate(net, env, n_episodes, max_steps):
    """deterministic 评估，返回 (平均回报, 着陆率)，作为 best.pt 的选择依据

    为何不用训练回报：训练局的回报含探索噪声（get_action 为 ε-greedy，
    1% 均匀随机 + 策略采样混合），用它挑 best 会挑到「运气好的一局」而非最好的策略。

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
    args = parser.parse_args()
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
    total_epoch = train_cfg['max_episode']

    lr = optim_cfg['lr']

    warmup_epochs = scheduler_cfg['warmup_epochs']
    min_lr_ratio = scheduler_cfg['min_lr_ratio']

    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    env = Rocket(max_steps=max_steps)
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
    ckpt_folder.mkdir(exist_ok=True)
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
        net.load_state_dict(ckpt_dict["model_G_state_dict"], strict=True)
        start_episode = ckpt_dict.get("episode_id", 0) + 1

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
        if REWARDS:
            best_reward = max(REWARDS)
        print(f"从 {resume_path.name} 恢复，起始 episode: {start_episode}，已加载 {len(REWARDS)} 条奖励记录, best_eval_return: {best_eval_return:.3f}")

    # TensorBoard 日志目录随 ckpt 目录走，续训时 episode 编号连续，
    # 曲线（x 轴为 episode）自然衔接，历史记录无需重放
    writer = SummaryWriter(log_dir=ckpt_folder / "runs")

    # 训练循环
    reward_buffer = []  # 两次保存之间的奖励缓冲
    last_completed = start_episode - 1  # 最后一个训练完整的 episode，供中断落盘使用
    try:
        for episode in range(start_episode, max_episode):
            # fig, ax = None, None
            # need_render = (episode % save_interval == 0 and episode > 0)
            state = env.reset()
            rewards, log_probs, values, masks, probs_list = [], [], [], [], []
            for step in range(max_steps):
                action, log_prob, value,probs = net.get_action(state)
                state, reward, done = env.step(action)
                rewards.append(reward)
                log_probs.append(log_prob)
                values.append(value)
                masks.append(1-done)
                probs_list.append(probs)
                # if need_render:
                #     fig, ax = env.render(fig=fig, ax=ax, wait_time=10)
                if done : # or step==max_steps-1
                    break
            # if need_render:
            #     ax.clear()
            #     plt.close(fig)
            
            # Qval = net.get_value(state) if masks[-1] else torch.zeros((), device=device)
            actor_loss, critic_loss, ac_loss, grad_metrics = net.update(
                rewards, log_probs, values, masks,
                gamma=discount_gamma,
                probs_list=probs_list,
                vf_coef=vf_coef,
                ent_coef=ent_coef)
            # 在模型中启用学习率调度器
            net.scheduler.step(episode) # 学习率调度：每 episode 一步（warmup 500 轮线性升温，之后余弦退火至 5%）

            ep_reward = np.sum(rewards)
            REWARDS.append(ep_reward)
            reward_buffer.append(build_episode_record(env, state, episode, ep_reward))
            last_completed = episode

            # TensorBoard 记录：x 轴统一用 episode，便于与 CSV / reward_curve.png 对照
            writer.add_scalar("train/reward", ep_reward, global_step=episode)
            if len(REWARDS) >= 50:
                writer.add_scalar("train/reward_ma50", float(np.mean(REWARDS[-50:])), global_step=episode)
            writer.add_scalar("train/steps", len(rewards), global_step=episode)
            writer.add_scalar("loss/actor", actor_loss, global_step=episode)
            writer.add_scalar("loss/critic", critic_loss, global_step=episode)
            writer.add_scalar("loss/total", ac_loss, global_step=episode)
            for name, value in grad_metrics.items():
                writer.add_scalar(f"grad/{name}", value, global_step=episode)
            if grad_metrics["actor_nonfinite_count"] or grad_metrics["critic_nonfinite_count"]:
                print(f"[警告] episode {episode} 梯度含 NaN/Inf："
                      f"Actor={grad_metrics['actor_nonfinite_count']}，"
                      f"Critic={grad_metrics['critic_nonfinite_count']}；"
                      "原始统计值已写入 TensorBoard，未替换异常梯度。")

            # 定期保存与可视化
            if episode % save_interval == 0 and episode > 0:

                print('episode id: %d, episode reward: %8.3f'% (episode, ep_reward))

                # 将缓冲的奖励追加写入 CSV
                flush_rewards_csv(rewards_csv, reward_buffer)
                reward_buffer = []

                # 学习率当前为固定值，待接入调度器后此处曲线即可反映其变化
                writer.add_scalar("train/lr", net.optimizer.param_groups[0]["lr"], global_step=episode)

                eval_return, eval_land = evaluate(net, env, eval_episodes, max_steps)
                writer.add_scalar("eval/return", eval_return, global_step=episode)
                writer.add_scalar("eval/landing_rate", eval_land, global_step=episode)
                # best 依据 deterministic 评估回报，而非带探索的单局训练回报
                improved = eval_return > best_eval_return
                if improved:
                    best_eval_return = eval_return

                # 组装检查点：权重 + 优化器 + 调度器 + 归一化尺度 + best 阈值（便于无损续训）
                ckpt = build_ckpt(net, env, episode, best_eval_return)
                # 保存 latest（始终覆盖）
                torch.save(ckpt, latest_path)
                if improved:
                    torch.save(ckpt, best_model_path)

                out_path = ckpt_folder / f"reward_curve.png" # reward_{episode:06d}
                plot_reward_curve(REWARDS, out_path)

    except KeyboardInterrupt:
        print(f"\n[中断] 收到 Ctrl-C，训练停在 episode {last_completed}，正在落盘…")
    finally:
        # 补齐最后一次 save_interval 之后的数据：中断时最多只丢当前这一局，
        # 而不是原来的最多 99 局奖励记录与权重进度
        if reward_buffer:
            flush_rewards_csv(rewards_csv, reward_buffer)
            torch.save(build_ckpt(net, env, last_completed, best_eval_return), latest_path)
            print(f"[落盘] 已补写 {len(reward_buffer)} 条奖励记录并更新 latest.pt"
                  f"（episode {last_completed}）")
        # 关闭 writer（内部会先 flush），保证中断时事件文件完整落盘
        writer.close()
