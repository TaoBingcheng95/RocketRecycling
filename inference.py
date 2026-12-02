"""
python inference.py --cfg cfg/default.yaml --ckpt-dir ckpts/20260920184605
"""
import sys
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
import torch
import yaml
import argparse

from src.rocket import Rocket
from src.policy import ActorCritic
from src.utils import resolve_device, check_state_scale


@torch.no_grad()
def run_inference_episode(net, env, max_steps, render=False, wait_time=10):
    """运行一局 deterministic 推理，返回（整局累计奖励，终止步奖励，fig，ax）。"""
    state = env.reset()
    total_reward = 0.0
    terminal_reward = 0.0
    fig, ax = None, None
    for _ in range(max_steps):
        action, _, _, _ = net.get_action(state, deterministic=True)
        state, reward, done = env.step(action)
        total_reward += float(reward)
        terminal_reward = float(reward)
        if render:
            fig, ax = env.render(fig=fig, ax=ax, wait_time=wait_time)
        if done:
            break
    return total_reward, terminal_reward, fig, ax


def load_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='cfg/default.yaml', help='配置文件路径')
    parser.add_argument('--ckpt-dir', required=True, help='检查点保存目录')
    parser.add_argument('--device', default='auto',
                        help='推理设备：auto（默认，cuda>mps>cpu）/ cpu / cuda / mps，与 train 同解析逻辑')
    args = parser.parse_args()
    return args



if __name__ == "__main__":

    args = load_args()
    
    #实验配置：默认 cfg/default.yaml，可传其他配置文件做对照实验
    cfg_path = Path(args.cfg)
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    print(f"[配置] {cfg_path}")

    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.exists():
        print(f"[配置] 保存目录不存在: {ckpt_dir}")
        sys.exit(1)
    print(f"[配置] 保存目录: {ckpt_dir}")

    # 解包为原变量名，主流程其余部分无需感知配置结构
    train_cfg = cfg['train']
    max_steps = train_cfg['max_steps']

    device = resolve_device(args.device)

    env = Rocket(max_steps=max_steps)
    net = ActorCritic(input_dim=env.state_dims,
                        output_dim=env.action_dims,)

    # 载入训练好的模型（优先 best_model，否则回退 latest）
    best_path = ckpt_dir / "best.pt"
    latest_path = ckpt_dir / "latest.pt"
    ckpt_file = best_path if best_path.exists() else (latest_path if latest_path.exists() else None)
    if ckpt_file is None:
        print(f"{ckpt_dir} 中未找到任何 checkpoint，请先训练模型")
        sys.exit(1)
    checkpoint = torch.load(ckpt_file, map_location='cpu', weights_only=True)
    # 归一化尺度校验：与续训同一函数，不一致直接报错而非静默跑出失真结果
    check_state_scale(checkpoint, env, ckpt_file.name)
    net.load_state_dict(checkpoint['model_G_state_dict'])
    net.to(device=device)
    net.eval()
    # 溯源信息：演示结果对应训练到哪一局、选优依据 best 评估回报是多少
    ep_id = checkpoint.get('episode_id')
    best_ret = checkpoint.get('best_eval_return')
    best_txt = (f"{best_ret:.1f}" if isinstance(best_ret, float) and np.isfinite(best_ret)
                else 'N/A')
    print(f"已加载 checkpoint: {ckpt_file}"
          f" | 训练至 episode: {ep_id if ep_id is not None else 'N/A'}"
          f" | best_eval_return: {best_txt}")

    # 动画演示：deterministic argmax，与训练探索的 multinomial 分支隔离。
    total_reward, terminal_reward, fig, ax = run_inference_episode(
        net, env, max_steps, render=True, wait_time=10)
    if env.already_crash:
        print('crash')
    if env.already_landing:
        print('landing')
    if env.already_timeout:
        print('timeout')
    if fig is not None:
        ax.clear()
        plt.close(fig)

    print(f"整局累计奖励: {total_reward:.2f}")
    print(f"终止步奖励: {terminal_reward:.2f}")
    print(f"最终状态:")
    x = env.latest_state['x']
    y = env.latest_state['y']
    vx = env.latest_state['vx']
    vy = env.latest_state['vy']
    theta = env.latest_state['theta']
    vtheta = env.latest_state['vtheta']
    phi = env.latest_state['phi']
    f = env.latest_state['f']
    step_id = env.latest_state['step_id']
    theta_deg = np.rad2deg(theta)
    vtheta_deg = np.rad2deg(vtheta)
    phi_deg = np.rad2deg(phi)
    print(f"x, y: {x:.2f} m, {y:.2f} m")
    print(f"vx, vy: {vx:.2f} m/s, {vy:.2f} m/s")
    # 终态判定用的是合速度而非分量，只印 vx/vy 容易误读为“都小于阈值就能着陆”
    v = float(np.hypot(vx, vy))
    print(f"|v|: {v:.2f} m/s")
    print(f"theta, vtheta: {theta_deg:.2f} °, {vtheta_deg:.2f} °/s")
    print(f"推力矢量角度: {phi_deg:.2f} °")
    print(f"推理步数: {step_id:.0f} / {max_steps} steps")
    # 触地四条条款的余量清单（v/theta/vtheta/x）：哪条越线一眼可见，免每次回查判定代码。
    # 实测值与阈值都取自 env.touchdown_report()，与 _is_landed/_is_crashed 同源，不会漂移。
    # 符号用 √/× 而非 ✓/✗：本机控制台 stdout 为 gbk/strict，U+2713/2717 不可编码，
    # 用 ✓ 会在这一行抛 UnicodeEncodeError 把整段终局输出截断。
    rep = env.touchdown_report()
    parts = ' | '.join(f"{name} {value:.2f}/{limit:g} {'√' if ok else '×'}"
                       for name, value, limit, ok in rep['clauses'])
    print(f"触地判定: {'已触地' if rep['touchdown'] else '未触地'} | {parts}")
