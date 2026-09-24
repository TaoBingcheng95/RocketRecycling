import sys
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
import torch
import yaml
import argparse

from src.rocket import Rocket
from src.policy import ActorCritic


def load_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='cfg/default.yaml', help='配置文件路径')
    parser.add_argument('--ckpt-dir', required=True, help='检查点保存目录')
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

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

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
    net.load_state_dict(checkpoint['model_G_state_dict'])
    net.to(device=device)
    net.eval()
    print(f"已加载 checkpoint: {ckpt_file}")

    # 动画演示
    state = env.reset()
    reward = float('-inf')
    fig, ax = None, None
    with torch.no_grad():
        for step in range(0,max_steps):
            action, _, _, _ = net.get_action(state)
            state, reward, done = env.step(action)
            fig, ax = env.render(fig=fig, ax=ax, wait_time=10)
            if done:
                if env.already_crash: 
                    print('crash')
                if env.already_landing: 
                    print('landing') 
                if env.already_timeout: 
                    print('timeout')
                break
    ax.clear()
    plt.close(fig)
    
    print(f"最终奖励: {reward:.2f}")
    print(f"最终状态:")
    # x, y, vx, vy, theta, vtheta, phi, f, step_id = env.latest_state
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
    print(f"theta, vtheta: {theta_deg:.2f} °, {vtheta_deg:.2f} °/s")
    print(f"推力矢量角度: {phi_deg:.2f} °")
    print(f"推理步数: {step_id:.0f} / {max_steps} steps")
