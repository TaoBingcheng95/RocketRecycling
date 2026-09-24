# ActorCritic
import random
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
        # x = x.view([1, -1])
        # x = x.reshape(1, -1)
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
                 min_lr_ratio=0.05, 
                 grad_clip=0.5): 
        super().__init__()

        self.output_dim = output_dim
        self.lr = lr
        self.total_epoch = total_epoch
        self.warmup_epochs = warmup_epochs
        self.min_lr_ratio = min_lr_ratio
        self.grad_clip = grad_clip
        
        # Actor（策略网络）：输出动作 logits
        self.actor = MLP(input_dim=input_dim, output_dim=output_dim)

        # Critic（价值网络）：输出状态价值 V(s)
        self.critic = MLP(input_dim=input_dim, output_dim=1)
        
        self.softmax = nn.Softmax(dim=-1) # 动作概率归一化

        # self.optimizer = optim.RMSprop(self.parameters(), lr=self.lr)
        # Adam：强化学习领域事实标准（A2C/PPO 默认），自适应步长对奖励量级不敏感，
        # 比 RMSprop 更稳健，尤其在终态奖励量级达数千的场景下
        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)

        # self.scheduler = None # 原始实现中没有调度器，此处为兼容性占位
        # 线性衰减调度
        # self.scheduler = optim.lr_scheduler.LambdaLR(
        #     self.optimizer,
        #     lr_lambda=lambda epoch: max(min_lr_ratio, 1.0 - epoch / self.total_epoch))
        # 线性 warmup + 余弦退火（衰减至 min_lr_ratio），比原线性衰减更平滑
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer, 
            lr_lambda=self._lr_lambda
        )

    def _device(self):
        """动态获取模型参数所在设备，避免与外部 .to(device) 解耦后失配"""
        return next(self.parameters()).device

    # @property
    # def device(self):
    #     """跟随实际参数设备，避免模型迁移后输入仍发往旧设备。"""
    #     return next(self.parameters()).device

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


    def get_action_dep(self, state, deterministic=False, exploration=0.01):
        """
        根据当前策略选择动作（带 ε-greedy 探索）
        存在 ε-greedy 的 off-policy 失配问题，标记为废弃，只为兼容原始设计的保留
        """
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)

        probs, value = self.forward(state)
        probs = probs.squeeze()
        value = value.squeeze()

        if deterministic:
            action_id = probs.argmax().item()
            return action_id, probs[action_id].detach(), value.detach(), probs.detach()
        else:
            if random.random() < exploration:
                action_id = random.randint(0, self.output_dim - 1)
                return action_id, probs[action_id].detach(), value, probs
            else:
                # probs_np = probs.detach().cpu().numpy()
                # action_id = np.random.choice(self.output_dim, p=probs_np)
                # multinomial 内部自带归一化，规避 float32 softmax 概率和漂移
                action_id = torch.multinomial(probs.detach(), 1).item()

        log_prob = torch.log(probs[action_id] + 1e-9)

        return action_id, log_prob, value, probs


    def get_value(self, state):
        """仅前向计算状态价值 V(s)，不采样动作"""
        state = torch.as_tensor(state, dtype=torch.float32, device=self._device()).reshape(1, -1)
        _, value = self.forward(state)
        value = value.squeeze()
        return value


    def update(self, rewards, log_probs, values, masks, 
               gamma:float=0.99, 
               probs_list=None,
               vf_coef=0.5, 
               ent_coef=0.01):
        """执行一次 A2C 更新（Actor + Critic 联合优化）

        返回 (actor_loss, critic_loss, ac_loss, grad_metrics)，供训练侧写入 TensorBoard。
        grad_metrics 为更新前梯度的标量字典，仅观测，不执行梯度裁剪。
        """
        # 计算折扣回报
        next_value = torch.zeros((), device=self._device())
        Qvals = calculate_returns(next_value, rewards, masks, gamma=gamma)
        # Qvals = torch.tensor(Qvals, dtype=torch.float32, device=self.device)
        Qvals = torch.stack(Qvals).reshape(-1).to(dtype=torch.float32).detach()

        log_probs = torch.stack(log_probs)
        values = torch.stack(values)
        n = log_probs.shape[0]
        assert Qvals.shape == (n,) and values.shape == (n,), \
            f"shape mismatch: Qvals{tuple(Qvals.shape)} values{tuple(values.shape)} " \
            f"log_probs{tuple(log_probs.shape)}"

        # 优势函数 用“回报-价值”计算优势
        raw_advantage = Qvals - values
        adv = raw_advantage.detach() # detach 后不反向传播到 Critic
        # adv_1 = adv - adv.mean() # 只检查中心化
        # adv_2 = adv / (adv.std() + 1e-9) # 只检查尺度变化
        # adv_norm = (adv - adv.mean()) / (adv.std() + 1e-9)

        # Actor 损失：最大化期望优势（负号是因为梯度下降）
        actor_loss = (-log_probs * adv).mean() # 只有 adv/adv_2 有效

        # Critic 损失：最小化 TD 误差平方
        critic_loss = 0.5 * raw_advantage.pow(2).mean() # 时序差分误差

        # 计算熵正则化 (Entropy Bonus) - 鼓励探索，防止策略过早坍缩
        entropy_loss = 0.0 # 占位，实际应计算 -sum(p * log(p))
        # 已接入 ac_loss（梯度流过 probs，probs_list 不能 detach）。
        # 注意：未启用 normalize_advantage 时，本项在数值上被 actor/critic 项
        # （量级 ~10³）完全淹没，等效不生效——真正的生效条件是三项配套切换。
        if probs_list is not None:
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
        # TODO 梯度裁剪是否是必须
        # 梯度裁剪：终态奖励量级大，价值损失易产生大梯度，裁剪后训练更稳定
        # if self.grad_clip is not None and self.grad_clip > 0:
        #     torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)

        self.optimizer.step()

        # detach 后转 float，避免返回值持有计算图
        return (float(actor_loss.detach()),
                float(critic_loss.detach()),
                float(ac_loss.detach()),
                grad_metrics)
