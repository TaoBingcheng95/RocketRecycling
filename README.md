# RocketRecyclingV1

基于 A2C (Advantage Actor-Critic) 强化学习算法的 2D 火箭回收控制 Demo。

## 项目简介

本项目构建了一个 2D 简化的火箭着陆环境，使用 A2C 算法训练智能体自主控制火箭完成回收着陆。火箭需要在指定区域内以低速度、接近垂直的姿态安全着陆。

## 项目结构

```
├── cfg/
│   └── default.yaml         # 训练超参数配置
├── ckpts/                   # 训练检查点与日志
├── doc/                     # 文档与分析记录
├── src/
│   ├── rocket.py            # 火箭着陆环境（物理仿真）
│   └── policy.py            # Actor-Critic 网络与 A2C 更新逻辑
├── train.py                 # 训练入口
├── inference.py             # 推理与动画演示
└── README.md                # 项目说明文档
```

## 环境设计

### 物理模型

- 2D 简化场景，欧拉积分驱动运动学与动力学
- 火箭受重力、推力（推力大小 × 喷嘴偏转角）、简化空气阻力共同作用
- 离散动作空间：3 档推力 (0.2g, 1g, 2g) × 3 档喷嘴角 (-30°, 0°, 30°) = 9 种组合

### 状态空间（8 维，归一化后输入网络）

| 分量 | 说明 |
|------|------|
| x, y | 质心位置 |
| vx, vy | 质心速度 |
| theta | 箭体姿态角 |
| vtheta | 角速度 |
| step_id | 当前步数 |
| phi | 推力矢量偏转角 |

### 终止条件

- **成功着陆**：触地时速度 < 15 m/s，位于目标区域内，姿态角 < 10°，角速度 < 10°/s
- **撞毁**：越界、触地速度过快、偏离目标、姿态失控
- **超时**：步数用尽（默认 800 步）

## 算法设计

### 网络结构

- **Actor** 与 **Critic** 各使用独立的 MLP，内含 NeRF 风格的位置编码（Positional Mapping），将低维状态映射到高维空间以增强拟合能力
- 3 层隐藏层（128 维）+ LeakyReLU 激活

### 训练策略

| 组件 | 配置 |
|------|------|
| 优化器 | Adam (lr=5e-5) |
| 学习率调度 | Warmup 500 轮线性升温 + 余弦退火至 5% |
| 折扣因子 γ | 0.999 |
| 价值损失系数 | 0.5 |
| 熵正则系数 | 0.01 |
| 探索 | ε-greedy (ε=0.01) |

### 关键设计

- **优势函数**：使用 `Q - V` 计算，Actor 侧 detach 阻断向 Critic 的反向传播，Critic 使用原始优势以保持梯度流
- **终态奖励**：着陆/撞毁奖励乘以剩余步数，鼓励尽快结束 episode
- **评估选优**：每 100 轮进行 20 局 deterministic 评估，以评估回报作为 `best.pt` 的选择依据
- **安全续训**：检查点保存完整状态（模型权重 + 优化器 + 调度器 + 归一化参数），支持 Ctrl-C 中断后无损恢复

## 使用方法

### 依赖

```bash
pip install torch numpy scipy matplotlib pyyaml tensorboard
```

### 训练

```bash
# 默认配置训练
python train.py

# 指定配置文件
python train.py --cfg cfg/default.yaml

# 从上次中断处续训
python train.py --resume
```

训练产物保存在 `ckpts/<timestamp>/` 目录下：
- `latest.pt` — 最新检查点（用于续训）
- `best.pt` — 评估回报最高的检查点（用于推理）
- `rewards.csv` — 每局训练记录
- `reward_curve.png` — 奖励曲线图
- `runs/` — TensorBoard 事件日志

### 推理与可视化

```bash
python inference.py --ckpt-dir ckpts/20260920145645
```

加载训练好的模型，运行一局火箭着陆动画并输出终态物理量。

### 查看训练日志

```bash
tensorboard --logdir ckpts/20260920145645/runs
```
