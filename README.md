# RocketRecycling

基于 A2C (Advantage Actor-Critic) 强化学习算法的 2D 火箭回收控制 Demo。

## 项目简介

本项目构建了一个 2D 简化的火箭着陆环境，使用 A2C 算法训练智能体自主控制火箭完成回收着陆。火箭需要在指定区域内以低速度、接近垂直的姿态安全着陆。

## 项目结构

```
├── cfg/
│   └── default.yaml         # 训练超参数配置
├── ckpts/                   # 训练检查点与日志
├── doc/
│   ├── main.pdf             # 论文/报告
│   └── ablation_and_training_optimization.md  # 消融实验与训练优化指南（实测基线参考值、实验队列与守则）
├── src/
│   ├── rocket.py            # 火箭着陆环境（物理仿真）
│   ├── policy.py            # Actor-Critic 网络与 A2C 更新逻辑
│   └── utils.py             # 共用工具（设备解析）
├── ablation.py              # 消融实验准备、启动、同进度对比与横评归档
├── eval_ckpts.py            # 跨 ckpt deterministic 配对横评（固定状态集 + 分桶 + McNemar + 归因）
├── train.py                 # 训练入口
├── inference.py             # 推理与动画演示
├── requirements.txt         # 依赖版本锁定（torch / numpy / scipy / matplotlib / PyYAML / tensorboard）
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
| 优化器 | Adam (lr=2e-4，2026-11-22 消融 B1 定标，原 5e-5) |
| 学习率调度 | Warmup 500 个外层 episode 线性升温 + 余弦退火至 1%（原 5%，尾部震荡由 A1b 消融修复） |
| 折扣因子 γ | 0.999 |
| 价值损失系数 | 0.5 |
| 熵正则系数 | 0.01 |
| Rollout | batched，`n_envs=2`，`max_episode=25000`（等数据量 50000 env-episode；2026-11-29 采纳 K=2/B3，依据是 deterministic 横评而非训练窗，代价墙钟 ~2.04×） |
| 探索 | 策略分布随机采样（multinomial）+ 熵正则，不使用 ε-greedy |

当前默认基线为 **B1 + A5 + B3**：B1 采纳 `lr=2e-4` 与 `min_lr_ratio=0.01`，A5 采纳 `rollout_mode=batched`，**B3（2026-11-29）采纳 `n_envs=2 / max_episode=25000`**（等数据量 50000 env-episode，与 `cfg/ablation/K2.yaml` 逐键相同）。A3 优势归一化与 A4 熵系数增大均未采纳；A6 决定保留 warmup；K=8 出局。

> 上述采纳判定依据的是**训练窗末窗**读数。2026-11-29 的 deterministic 配对横评（[doc/ablation_and_training_optimization.md §8](doc/ablation_and_training_optimization.md)）给出不同排序（K2 94.5% > A1 73.5% > A6 73.0% > A1b 70.0% > B2/A5 49.5%）：A5 的收益口径因此**收窄为墙钟 2.19×**，不再声称终值更优；K=2 是否取代 K=4 转由 `K2s7`/`K2s123` 两个同配置跨 seed 复现臂回答（见 doc §8.4）。
>
> **终审与采纳（2026-11-29 21:20，doc §8.6）**：跨 seed 复现已跑满并横评——K=2 优于 K=4 在 seed 42/7/123 上 3/3 成立（94.5% / 87.5% / 69.5%，vs B2 49.5%，均 p<0.001 过 Bonferroni），幅度为 **+20~+45pp**、far 桶优势仅 2/3 复现，代价墙钟 **2.04~2.13×**。**用户已裁决采纳 K=2（B3）**：`cfg/default.yaml` 现为 `n_envs=2 / max_episode=25000`，`ablation.py` 全局主对照同步切为 K2 run。

> **种子默认值**：`train.py` 的 `--seed` 默认为 **42**。本任务存在"存活刷分"退化 attractor，且 A2C 早期采样噪声会被自生成数据的闭环放大成完全不同的结局——实测不播种裸跑曾抽中退化轨迹（同配置同代码，末窗 landing 0%）；seed 42 是经 B2 逐位复现验证（12500 集回报一字不差）的成功轨迹。需要随机抽签（如估计 seed 失败率）时传 `--seed -1` 关闭播种。

### 关键设计

- **优势函数**：使用 `Q - V` 计算，Actor 侧 detach 阻断向 Critic 的反向传播，Critic 使用原始优势以保持梯度流
- **奖励设计**：每步为基础塑形奖励（距目标越近、姿态越垂直越高，多数正常飞行状态为正，极端位置或累计姿态下可为负）；着陆/撞毁时终态奖励叠加 `5·exp(-v/10)` 速度项并乘以剩余步数（下限截断为 1，避免最后一步终结时奖励归零），鼓励尽快结束 episode
- **评估选优**：每 100 个外层 episode 进行 20 局 deterministic 评估，以评估回报作为 `best.pt` 的选择依据
- **默认播种 seed=42**：三套 RNG（python/numpy/torch）在 env/网络创建前统一播种，取 B2 逐位复现验证过的成功轨迹；`--seed -1` 可关闭（无播种裸跑可能抽中末窗归零的存活刷分退化轨迹）
- **安全续训**：检查点保存模型权重、优化器、调度器、归一化尺度、奖励版本和关键训练配置；续训会校验 `state_scale`、奖励版本、配置一致性及非空训练区间，不一致直接报错而非静默失真或空跑
- **梯度观测**：每次 update 前记录 Actor/Critic 梯度范数、最大绝对值与非有限元素数到 TensorBoard（仅观测不裁剪；实测数千局无非有限梯度，裁剪保留为条件触发项）

## 使用方法

### 依赖

```bash
pip install -r requirements.txt
```

版本按本机 conda env `torchenv`（Python 3.13.18 / torch 2.14.1+cu130）实测锁定。需要 GPU 版 torch 时先按 requirements.txt 头部注释指定 PyTorch 索引；`==2.14.1` 已能匹配 `2.14.1+cu130`，不会覆盖本机 CUDA 构建。

### 测试

```bash
python -m unittest discover -s tests -v
```

### 训练

```bash
# 默认配置训练（默认已播种 seed=42，走 B2 验证过的成功轨迹）
python train.py

# 指定配置文件
python train.py --cfg cfg/default.yaml

# 从上次中断处续训
python train.py --resume

# 指定计算设备：cpu（默认）/ cuda / mps / auto（cuda>mps>cpu）
python train.py --device auto

# 默认已是 K=2 batched rollout（B3）：25000 外层 × 2 = 50000 env-episode
# 回退旧的 A5/K=4 默认：同时改 cfg 的 n_envs=4 与 max_episode=12500（无 CLI 覆盖）
# 回退旧顺序路径（K=1，与 A1b 配置等价）
python train.py --n-envs 1 --rollout-mode sequential

# 按消融结果自动核对真实末窗 [45k,50k) 与终审判定
python ablation.py compare --exp A5

# 复现 K2 基线的完整验证条件：default.yaml（K=2）+ seed 42（已是默认）+ CPU 单线程
python train.py --threads 1

# 关闭播种（python/numpy/torch 三套 RNG 不固定）：每次运行独立抽取轨迹，
# 可能抽中退化分支，仅用于估计 seed 失败率等场景
python train.py --seed -1
```

训练产物保存在 `ckpts/<timestamp>/` 目录下：
- `latest.pt` — 最新检查点（用于续训）
- `best.pt` — 评估回报最高的检查点（用于推理）
- `rewards.csv` — 每个外层 episode 的首个环境（envs[0]）训练记录；K>1 时外层编号需乘 K 对齐 env-episode 进度
- `reward_curve.png` — `envs[0]` 的原始回报与 50 点滑动平均，横轴为外层 episode
- `runs/` — TensorBoard 事件日志；`train/reward`、`train/reward_ma50` 和 `train/reward_env0_ma50` 为 `envs[0]` 口径，`train/reward_env_mean/std` 为全部环境观测，`train/steps` 为总 env-step，`train/steps_env0` 为 `envs[0]` 单局步数

### 跨 ckpt 横评（deterministic 配对）

```bash
# 独立入口：默认面板 + best/latest 双 ckpt + 全矩阵配对（复用固化状态集）
python eval_ckpts.py --panel default --ckpt both --pairwise all --states 200 --states-file ckpts/eval/20261129152512/states.csv --threads 1

# 接入消融流程：横评读数追加进各臂 experiment.md 档案
python ablation.py eval --exp A1 A1b A3 A4 A5 A6 K2 K8 --panel default --states-file ckpts/eval/20261129152512/states.csv --threads 1
```

`--ref` 默认已是当前采纳基线 **K2**（2026-11-29 两个脚本同步迁移）。跨 seed 终审轮当时为直接对比旧基线，显式传了 `--ref B2`（产物 `ckpts/eval/20261129211334/`）。

在同一组固定初始状态（`Rocket._random_state()` + `--states-seed 42`，默认 200 个）上，以部署口径的 argmax 策略复推每个检查点，按 |x0| 分 near/mid/far 三桶给出 landing 率与 Wilson 95% CI，对 `--ref` 做精确二项 McNemar（+ Bonferroni），并用 `touchdown_report()` 的条款命中做失败归因。产物写入 `ckpts/eval/<timestamp>/{report.md,summary.csv,per_state.csv,states.csv}`。

跨轮次比较必须复用同一状态集，例如 `--states-file ckpts/eval/20261129152512/states.csv`。ckpt 数量多时耗时线性增长（首轮 26 项 / 22 个唯一权重 ≈ 5.7 min；跨 seed 终审轮 30 项 / 26 个唯一权重 ≈ 6.8 min，均 cpu 单线程），可先 `--dry-run` 列面板。

横评是每个消融臂的**终审必做项**（doc §5 守则 #8）：`compare` 的训练窗读数带 multinomial 探索，与部署时的 argmax 行为不同源，不得用于采纳/取代决策。跨 seed 复现臂（`K2s7`/`K2s123`，与 K2 同配置、仅 seed 不同）不参与 PASS/FAIL 判定，`compare` 只报跨 seed 分布；两臂已于 2026-11-29 跑满并完成终审，据此采纳 K=2 为新默认（doc §8.6）。

### 推理与可视化

```bash
python inference.py --ckpt-dir ckpts/ablation/K2/20261124004720          # 当前采纳基线（K=2）
python inference.py --ckpt-dir ckpts/_b2_threads1/20261123213554         # 旧基线 B2（K=4）
```

加载训练好的模型，以贪心（argmax，deterministic）策略运行一局火箭着陆动画，并输出检查点溯源信息（训练至的 episode、best 评估回报）、整局累计奖励、终止步奖励与终态物理量，结果可复现。加载时会校验 `state_scale` 与当前配置一致。推理默认 `--device auto`（与训练共用同一设备解析逻辑）。

### 查看训练日志

```bash
tensorboard --logdir ckpts/ablation/K2/20261124004720/runs
```
