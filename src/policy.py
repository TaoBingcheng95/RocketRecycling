# ActorCritic
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim



def calculate_returns(next_value, rewards, masks, gamma=0.99):
    """
    计算折扣回报（discounted returns）
    https://blog.csdn.net/mooneve/article/details/143935591
    """
    R = next_value
    returns = []
    for r, m in zip(reversed(rewards), reversed(masks)):
        R = r + gamma * R * m
        returns.insert(0, R)
    return returns


@torch.no_grad()
def collect_gradient_stats(module):
    """只读统计当前梯度；保留 NaN/Inf，并单独记录非有限元素数。"""
    grads = [p.grad.detach() for p in module.parameters()
             if p.grad is not None and p.grad.numel() > 0]
    if not grads:
        return {"norm": 0.0, "abs_max": 0.0, "nonfinite_count": 0}

    # 使用双精度累积，避免大但有限的梯度在平方求和时溢出。
    norms = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64)
                         for g in grads])
    total_norm = torch.linalg.vector_norm(norms)
    abs_max = torch.stack([g.abs().max() for g in grads]).max()
    nonfinite_count = torch.stack([(~torch.isfinite(g)).sum() for g in grads]).sum()
    return {
        "norm": float(total_norm),
        "abs_max": float(abs_max),
        "nonfinite_count": int(nonfinite_count),
    }


class PositionalMapping(nn.Module):
    """
    位置编码层（来自 NeRF 论文）
    将低维连续坐标映射到高维空间，便于 MLP 拟合高频函数
    
    原理：使用不同频率的正弦/余弦函数编码输入坐标
    参考: https://arxiv.org/pdf/2003.08934.pdf
    """
    def __init__(self, input_dim, L=5, scale=1.0):
        """
        input_dim: 输入维度（状态维度）
        L: 位置编码的频率级数，输出维度为 input_dim * (2*L + 1)
        scale: 输入坐标缩放因子，控制编码的频率范围
        """
        super().__init__()
        self.L = L
        self.output_dim = input_dim * (L*2 + 1)
        self.scale = scale

    def forward(self, x):
        if self.L == 0:
            return x * self.scale
        x = x * self.scale
        h = [x]
        for i in range(self.L):
            x_sin = torch.sin(2**i * np.pi * x)
            x_cos = torch.cos(2**i * np.pi * x)
            h.append(x_sin)
            h.append(x_cos)

        return torch.cat(h, dim=-1) / self.scale


class MLP(nn.Module):
    """
    多层感知机（MLP），内置位置编码
    用于 Actor 和 Critic 的共享网络结构
    """
    def __init__(self, input_dim, output_dim, h_dim = 128, L=7):
        super().__init__()

        self.mapping = PositionalMapping(input_dim=input_dim, L=L)
        self.input_dim = input_dim
        
        # 三层隐藏层 + 输出层，使用 LeakyReLU 激活
        self.linear1 = nn.Linear(self.mapping.output_dim, h_dim)
        self.linear2 = nn.Linear(h_dim, h_dim)
        self.linear3 = nn.Linear(h_dim, h_dim)
        self.linear4 = nn.Linear(h_dim, output_dim)
        self.relu = nn.LeakyReLU(0.2)

    def forward(self, x):
        """前向传播，shape x: 1 x m_token x m_state"""
        x = x.reshape(-1, self.input_dim)
        x = self.mapping(x)
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.relu(self.linear3(x))
        x = self.linear4(x)
        return x

# -----------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """
    Actor-Critic 网络（A2C 算法）
    Actor 输出离散动作概率，Critic 输出状态价值估计
    """
    def __init__(self, input_dim, output_dim, 
                 lr=5e-5,
                 total_epoch=50001,
                 warmup_epochs=500, 
                 min_lr_ratio=0.05): 
        super().__init__()

        self.output_dim = output_dim
        self.lr = lr
        self.total_epoch = total_epoch
        self.warmup_epochs = warmup_epochs
        self.min_lr_ratio = min_lr_ratio
        
        # Actor（策略网络）：输出动作 logits
        self.actor = MLP(input_dim=input_dim, output_dim=output_dim)

        # Critic（价值网络）：输出状态价值 V(s)
        self.critic = MLP(input_dim=input_dim, output_dim=1)
        
        self.softmax = nn.Softmax(dim=-1) # 动作概率归一化

        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)

        # 线性 warmup + 余弦退火（衰减至 min_lr_ratio）
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer, 
            lr_lambda=self._lr_lambda
        )

    def _device(self):
        """动态获取模型参数所在设备，避免与外部 .to(device) 解耦后失配"""
        return next(self.parameters()).device

    def _lr_lambda(self, epoch):
        """warmup 阶段线性升温，之后按余弦曲线退火到 min_lr_ratio"""
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            return (epoch + 1) / self.warmup_epochs
        total = max(1, self.total_epoch - self.warmup_epochs)
        progress = min(1.0, (epoch - self.warmup_epochs) / total)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine


    def forward(self, x):
        """前向传播，shape x: batch_size x m_token x m_state"""
        y = self.actor(x)
        probs = self.softmax(y)
        value = self.critic(x)
        return probs, value


    def get_action(self, state, deterministic=False):
        """根据当前策略选择动作

        探索采用「纯策略采样 + 熵正则」（见 update），不使用 ε-greedy：
        ε-greedy 用均匀分布选动作、却用 log π(a) 记梯度，属 off-policy 失配；
        实测 30 局中 ε 触发 95 次，其中 51 次（54%）落在 p<0.01 的动作上，
        最坏 log π(a) ≈ -20.7，乘以量级数千的 advantage 后单步 actor 项达 2e4，
        约为正常 on-policy 样本的千倍——即 1% 的步数在注入千倍量级的离群梯度。
        熵正则已提供充分的探索压力，无需额外的 ε-greedy。

        返回 (action_id, log_prob, value, probs)：
        - 训练模式：log_prob / value / probs 保留梯度（用于策略梯度与熵计算）
        - deterministic 模式：全部 detach，避免推理时持有计算图
        """
        state = torch.as_tensor(state, dtype=torch.float32, device=self._device()).reshape(1, -1)
        probs, value = self.forward(state)
        # probs torch.Size([1, 9])
        # value torch.Size([1, 1])
        probs = probs.squeeze() # probs = probs[0, :]
        value = value.squeeze() # value = value[0]

        if deterministic:
            action_id = probs.argmax().item()
            return action_id, probs[action_id].detach(), value.detach(), probs.detach()
        else:
            # multinomial 内部自带归一化，规避 float32 softmax 概率和漂移
            action_id = torch.multinomial(probs.detach(), 1).item()

        log_prob = torch.log(probs[action_id] + 1e-9)

        return action_id, log_prob, value, probs

    def get_actions(self, states):
        """K 个状态堆一次前向（A5 batched rollout）。states: list[K] of [dim]。
        返回 (action_ids:list[int], log_probs[K], values[K], probs[K])，训练态保留梯度。
        与逐条 get_action 数学等价（同分布 multinomial），仅 RNG 消耗顺序不同。

        仅保留 get_action 原样不动供 n_envs=1 旧路径与推理复用；本方法把 K 个
        batch=1 顺序前向合并为一次 [K,dim] 前向，省掉小算子调度开销（doc §3.1 判定的
        墙钟瓶颈）。log_probs[j]/value[j]/probs[j] 按行分回各 env 缓冲，value 与 probs
        不得 detach（critic 回归 + 熵项要梯度）。
        """
        x = torch.as_tensor(np.asarray(states), dtype=torch.float32,
                            device=self._device()).reshape(-1, self.actor.input_dim)
        probs, value = self.forward(x)          # probs [K,out], value [K,1]
        value = value.squeeze(-1)               # [K]，保留 critic 梯度
        action_ids = torch.multinomial(probs.detach(), 1).squeeze(-1)   # [K]
        log_probs = torch.log(probs.gather(1, action_ids.unsqueeze(-1)).squeeze(-1) + 1e-9)
        return action_ids.tolist(), log_probs, value, probs

    def update(self, episodes, probs_list, 
               gamma:float=0.99, 
               vf_coef=0.5, 
               ent_coef=0.01,
               normalize_advantage=False):
        """执行一次 A2C 更新（Actor + Critic 联合优化）

        episodes: 若干条轨迹，每条为 (rewards, log_probs, values, masks) 列表；
        单环境时长度为 1。回报逐轨迹计算（各自终态置 0）后拼接，与逐条 update
        不同之处在于只取一次梯度均值。
        normalize_advantage: A3 消融开关（#9 优势归一化），True 时把 actor 使用的
        优势归一到 O(1)（critic 损失仍用原始 TD 误差）；默认 False 与既有基线逐位一致。
        返回 (actor_loss, critic_loss, ac_loss, grad_metrics, obs_metrics)，
        供训练侧写入 TensorBoard。grad_metrics 为更新前梯度的标量字典，
        仅观测，不执行梯度裁剪；obs_metrics 为本步的纯观测标量（熵与优势量级，
        不参与 loss/梯度），见 doc/ablation_and_training_optimization.md 的 A3/A4。
        """
        # 逐轨迹折扣回报，再按轨迹顺序拼接成批量缓冲
        # 清单 #6 审核结论（不启用 timeout bootstrap）：终态含超时一律按真终止
        # 处理（next_value=0）。本奖励结构下悬停态每步回报恒正、V 为正，对
        # timeout 做 V(s_T) 接续反而给悬停提供合法延续价值；且实测 timeout 占比
        # 已降至 ~0.1%，要解决的问题几乎不存在。若某 run timeout 占比回升且
        # landing 平台偏低，再重议。
        next_value = torch.zeros((), device=self._device())
        Qs, logs, vals = [], [], []
        for rewards, log_probs, values, masks in episodes:
            Qs += calculate_returns(next_value, rewards, masks, gamma=gamma)
            logs += log_probs
            vals += values
        Qvals = torch.stack(Qs).reshape(-1).to(dtype=torch.float32).detach()

        log_probs = torch.stack(logs)
        values = torch.stack(vals).reshape(-1)
        n = log_probs.shape[0]
        assert Qvals.shape == (n,) and values.shape == (n,), \
            f"shape mismatch: Qvals{tuple(Qvals.shape)} values{tuple(values.shape)} " \
            f"log_probs{tuple(log_probs.shape)}"

        # 优势函数 用“回报-价值”计算优势
        raw_advantage = Qvals - values
        adv = raw_advantage.detach() # detach 后不反向传播到 Critic
        # A3 消融（#9）：把 actor 使用的优势标准化到 O(1)。作用域仅限 actor_loss，
        # critic_loss 仍用未归一化的 raw_advantage（标准 TD 误差平方）——归一化只
        # 重写 actor/critic 有效学习率配比（actor 梯度尺度骤缩 ~150×）并让 ent_coef
        # 自然落到合理区间，不改变 critic 的回归目标。详见 doc §2 #9。
        if normalize_advantage:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Actor 损失：最大化期望优势（负号是因为梯度下降）
        actor_loss = (-log_probs * adv).mean()

        # Critic 损失：最小化 TD 误差平方
        critic_loss = 0.5 * raw_advantage.pow(2).mean() # 时序差分误差

        # 计算熵正则化 (Entropy Bonus) - 鼓励探索，防止策略过早坍缩
        # 梯度流过 probs，probs_list 元素不能 detach。
        # 注意：未启用 normalize_advantage 时，本项在数值上被 actor/critic 项
        # （量级 ~10³）完全淹没，等效不生效——真正的生效条件是三项配套切换。
        probs = torch.stack(probs_list)
        entropy_loss = -(probs * torch.log(probs + 1e-9)).sum(-1).mean()
        
        ac_loss = actor_loss + vf_coef*critic_loss - ent_coef * entropy_loss

        self.optimizer.zero_grad()
        ac_loss.backward()

        # 统计总损失的实际梯度：Actor 包含熵项，Critic 包含 vf_coef。
        # `grad/actor_norm`	Actor 全部参数梯度的合并 L2 范数
        # `grad/critic_norm`	Critic 全部参数梯度的合并 L2 范数
        # `grad/actor_abs_max`	Actor 梯度元素的最大绝对值
        # `grad/critic_abs_max`	Critic 梯度元素的最大绝对值
        grad_metrics = {}
        for name, module in (("actor", self.actor), ("critic", self.critic)):
            for stat, value in collect_gradient_stats(module).items():
                grad_metrics[f"{name}_{stat}"] = value
        # 清单 #8 审核结论：暂不启用梯度裁剪，转为条件触发项——两 run 合计 7 万+
        # 次更新实测非有限梯度 0 次，且 Adam 步长≈lr、与梯度幅值近似解耦，
        # “大梯度→大跳步”不成立；固定阈值反而会把几乎每次 critic 更新都裁掉。
        # 触发条件：grad/*_nonfinite_count > 0，或 grad/actor_abs_max 持续超出
        # 历史量级（已验证基线 max≈2e2）一个量级；届时把阈值做成 cfg 配置项再启用。
        # if <触发条件>:
        #     torch.nn.utils.clip_grad_norm_(self.parameters(), <cfg 阈值>)

        self.optimizer.step()

        # 纯观测标量（不参与 loss/梯度，detach 后转 float）：
        # entropy：每步策略熵均值 H(π)，上限 ln(n_actions)=ln9≈2.20——A3/A4 的直接读数，
        #   当前 ent_coef×H 与 loss 量级差 ~5 个数量级即熵正则被淹没；
        # adv_rms：优势 RMS（≡ sqrt(2*critic_loss)），衡量 actor 梯度尺度，
        #   归一化消融（#9/A3）前后该值应从 ~1e2 变为 ~1。
        obs_metrics = {
            "entropy": float(entropy_loss.detach()),
            # adv_rms：actor 实际使用的优势 RMS（≡ sqrt(2*critic_loss) 仅当未归一化）。
            #   未启用归一化（基线/A4）≈ 原始 TD 误差 RMS ~1e2；启用 A3 归一化后应 ~1，
            #   即“归一化是否生效”的直接单指标读数（见 doc §5/§7）。
            "adv_rms": float(adv.pow(2).mean().sqrt()),
        }

        # detach 后转 float，避免返回值持有计算图
        return (float(actor_loss.detach()),
                float(critic_loss.detach()),
                float(ac_loss.detach()),
                grad_metrics,
                obs_metrics)
