"""消融实验驱动脚本（方法论见 doc/ablation_and_training_optimization.md）

子命令：
  python ablation.py prepare --exp A1     # 生成单变量 cfg 与实验档案（不改默认配置）
  python ablation.py run --exp A1         # prepare 后启动训练（默认后台，写日志文件）
  python ablation.py compare --exp A1     # 同进度窗口横向对比 + 判定（可对未完成 run 随时执行）
  python ablation.py eval --exp A1b        # 固定状态集 deterministic 配对横评（委托 eval_ckpts.py）
  python ablation.py eval                  # 不给 --exp 则跑默认满训面板，不回写档案

守则落地方式：
  - 单变量/结构性臂：生成的 cfg 与 base 仅差注册表声明的键；历史终审臂冻结 cfg，避免默认迁移后漂移；
  - 控变量：实验臂固定 --seed 42（复现臂除外，其 seed 在注册表固化）；历史臂在注册表显式
    固化对照，新臂默认对照当前 A5/B2 基线。窗口统计按 env-episode 对齐，判定只看 5000 局
    窗口的量级差，不看单局；
  - 同进度横向对比：按 5000 局窗口对齐；lr 调度形状与 max_episode 绑定（余弦按总局长数
    退火），因此实验臂必须跑完整 max_episode（与对照一致），提前终止只对比公共进度段；
  - 可随时 Ctrl-C 实验臂：train.py 中断落盘完整，compare 自动取 episode 最小的公共上界；
  - 两条读数口径不互替：compare 看训练窗（带 multinomial 探索、看学习过程），eval 看
    deterministic 部署口径（固定状态集 + 分桶 + McNemar 配对检验），前者不能当后者用；
    每臂跑满后 eval 是终审必做项（doc §5 守则 #8），读数自动回写 experiment.md；
  - 复现臂（replicate，如 K2s7/K2s123）：与基准臂同 cfg、唯一差异是 seed，不构成新变量，
    因此 compare 不判 PASS/FAIL，只报跨 seed 的训练窗分布；K=2 是否取代 K=4 同样走横评
    （已定：2026-11-29 跨 seed 终审后采纳 K=2 为新默认，doc §8.6）。
"""
import argparse
import copy
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = ROOT / 'cfg' / 'default.yaml'
ABL_CFG_DIR = ROOT / 'cfg' / 'ablation'
CKPT_ROOT = ROOT / 'ckpts' / 'ablation'

# 2026-11-29 采纳 K=2 为新默认基线（doc §8.6：deterministic 横评 seed 42/7/123 =
# 94.5/87.5/69.5% 全部显著高于 K=4 的 49.5%，代价墙钟 2.04~2.13×）；default.yaml 现与
# cfg/ablation/K2.yaml 逐键相同，故全局主对照取 K2 run（seed42/threads=1）。
# B2（_b2_threads1，K=4）降为次对照，用于看新臂相对上一个基线的血缘。
# 对照组写成 (run_dir, env_per_outer)，避免把 batched 的外层 episode 误当 env-episode。
B2_CONTROL = ROOT / 'ckpts' / '_b2_threads1' / '20261123213554'
K2_CONTROL = CKPT_ROOT / 'K2'
LEGACY_CONTROLS = [ROOT / 'ckpts' / '20261121204421',
                   ROOT / 'ckpts' / '20260920184605']
CONTROL_DIRS = [(K2_CONTROL, 2), (B2_CONTROL, 4)]
TARGET_ENV_EPISODES = 50000
SEQ_BENCHMARK_MS_PER_ENV_STEP = 0.5548
NOISE_BAND_PP = 35.0
# 2026-11-29 正式横评固化的状态集：后续轮次复用它才能跨轮次比 landing/p（doc §8.1）
EVAL_STATES_ANCHOR = ROOT / 'ckpts' / 'eval' / '20261129152512' / 'states.csv'

# 与 train.py CSV_HEADER 保持一致
CSV_HEADER = ['Episode', 'Reward', 'X', 'Y', 'Vx', 'Vy', 'Theta', 'Vtheta',
              'StepId', 'Phi', 'Crash', 'Landing', 'Timeout']
WINDOW = 5000  # 汇报/判定窗口（局）

EXPERIMENTS = {
    'A1': {
        'key': 'optimizer.lr', 'value': 2.0e-4,
        'desc': '峰值 lr 5e-5 -> 2e-4',
        'hypothesis': '前 15k 局 landing 爬升显著快于对照',
        'requires_code': False,
        'status': 'completed',
        'frozen_cfg': True,
        'controls': [ROOT / 'ckpts' / '20261121204421', ROOT / 'ckpts' / '20260920184605'],
        # 判定：[0k,5k)..[10k,15k) 各窗口 landing >= 主对照-2pp，
        # 且平均提升 > +2pp，非有限梯度 = 0
        # 终审(2026-11-22)：假设证实（首达40%提速2.1x）但规则判 FAIL：末期训练窗
        # -13.2pp 尾部震荡；best.pt eval 3074 仍超对照 2332。详见 ckpts/ablation/A1/experiment.md
    },
    'A1b': {
        'base': 'A1',   # 基于 A1.yaml 而非 default.yaml：单变量对象是 A1 run
        'key': 'scheduler.min_lr_ratio', 'value': 0.01,
        'desc': 'A1(2e-4) 峰值 + 退火尾部 5% -> 1%',
        'hypothesis': '更深尾部退火能同时保住早程速度与末期稳定（训练窗 landing ≥85%）',
        'requires_code': False,
        'status': 'completed',
        'frozen_cfg': True,
        'controls': [CKPT_ROOT / 'A1'],   # 对照即 A1 run 本身
        # 规则修订（2026-11-22 中期 25k）：min_lr_ratio 在 lr 曲线分岔（实测 ≥30k）前惰性，
        # 惰性段不得罪（实测同 seed 混沌路径噪声带 ±35pp），早程只要求落后收窄
        # 终审(2026-11-22)：FAIL——仅末窗 83.0%<85% 未达，尾窗 +8.5pp 五窗全正、熵修复，
        # 机制假设验证成功；详见 ckpts/ablation/A1b/experiment.md
    },
    'A2': {
        'key': 'scheduler.min_lr_ratio', 'value': 0.2,
        'desc': '退火尾部 0.05 -> 0.2',
        'hypothesis': '最后 10k 局不再平台化（末期 landing > 82.2%）',
        'requires_code': False,
        'status': 'cancelled',
        'reason': 'A1 已表明尾部问题并非低 lr 独有，A1b 反向验证优先；本臂未执行。',
        'controls': LEGACY_CONTROLS,
    },
    'A3': {
        'base': 'A1b',
        'key': 'train.normalize_advantage', 'value': True,
        'desc': '优势归一化 off -> on（actor 用的 adv 归到 O(1)，critic 仍原始 TD）',
        'hypothesis': '合理化 actor/critic 配比并让熵探索自然生效，加速/稳定中期收敛',
        'requires_code': False,
        'status': 'completed',
        'frozen_cfg': True,
        'controls': [CKPT_ROOT / 'A1b'] + LEGACY_CONTROLS,
        # 代码开关已就绪(2026-11-22)：policy.update(normalize_advantage) + cfg train 键
        # （default=false 不影响新基线）。判定：同进度 landing + 末期 eval landing 双对比，
        # 与 A4 二选一（A4 已 FAIL），归一化后 train/adv_rms 应从 ~1e2 降到 ~1
        # 终审(2026-11-22，run 20261122190814，已跑满 50k)：FAIL——adv_rms~1 确认生效但假设证伪：
        # 首达40% 31909 vs A1b 14326（慢2.2×）、末窗 57.7% vs 83%（−25pp）、best 2372<2756、
        # eval 末段 0.37<0.65；机制健康但末期熵高位 1.65 拖累 commit，不取代 A1b，default 保持 false
    },
    'A4': {
        'base': 'A1b',
        'key': 'train.ent_coef', 'value': 100.0,
        'desc': '熵系数 0.01 -> 1e2（与优势量级对齐，不做归一化）',
        'hypothesis': '激活被淹没的熵探索可加速中期收敛',
        'requires_code': False,
        'status': 'completed',
        'frozen_cfg': True,
        'controls': [CKPT_ROOT / 'A1b'] + LEGACY_CONTROLS,
        # 终审(2026-11-22，run 20261122174453)：FAIL——ent_coef=100 矫枉过正，train/entropy
        # 钉在上限 ln9≈2.197（策略退化为均匀随机）、23.9k 局 landing 全程 0%（100% crash）、
        # 非有限梯度 0。证伪的是“对齐到 ~1e2 即可”的尺寸假设，非“熵探索无用”；详见 doc §4
    },
    'A6': {
        'key': 'scheduler.warmup_epochs', 'value': 0,
        'desc': '移除 warmup（500 -> 0）',
        'hypothesis': '预期影响≈0，兜底确认',
        'requires_code': False,
        'status': 'completed',
        'controls': [(B2_CONTROL, 4), CKPT_ROOT / 'A1b'],
        # 2026-11-23 A5 采纳后，A6 base=default.yaml 已含 n_envs=4/rollout_mode=batched/max_episode=12500，
        # 故 A6 arm 继承 batched（单变量只动 warmup_epochs）。compare 需 env_per_outer=4 对齐 env-episode 轴
        # （否则 arm 外层 ep 被当 env-ep 与 n_envs=1 对照错位 4×）。真正的单变量对照应看 vs B2
        # （同 batched、仅 warmup=500，run ckpts/_b2_threads1）；A1b 仅作 secondary sequential 参考。
        'env_per_outer': 4,
    },
    # A5（batched rollout）：结构性代码/接口改动已就绪（policy.get_actions + train.py batched 分支），
    # 非单键 cfg，改用 multi/overrides 多键描述；n_envs/rollout_mode 由 cfg 驱动，train.py 会读取。
    'A5': {
        'desc': 'A5 batched rollout：K 个 live env 堆一次 forward（rollout_mode=batched, n_envs=4）',
        'hypothesis': 'forward batching 省 K 次小算子调度开销，等数据量下墙钟明显缩短'
                      '（micro-benchmark 实测 seq=0.5548 vs batch=0.2244 ms/env-step，加速 2.47×）',
        'requires_code': False,
        'status': 'completed',
        'frozen_cfg': True,
        'multi': True,
        'base': 'A1b',
        'controls': [CKPT_ROOT / 'A1b'] + LEGACY_CONTROLS,
        'overrides': {
            'train.rollout_mode': 'batched',
            'train.n_envs': 4,
            'train.max_episode': 12500,   # 等数据量：50000 env-episode / K=4；total_epoch 自动=12500
        },
        # compare 按 env-episode 轴对齐（×K 换算），故给窗口映射标注每外层 env 数
        'env_per_outer': 4,
        # 判定：非严格单变量（K>1 改 update 粒度与 RNG 顺序，视作新基线候选）。
        # go/no-go 闸已过（加速 2.47×≥1.5×，非有限梯度=0、adv_rms seq≈batch）；
        # 终判看 [45k,50k) env-episode 窗 landing vs A1b 同 env-episode 进度 + 总墙钟对比（基线需 --threads 1 复跑取 ms/步）。
    },
    # K 扫参（batched 并行度）：A5 采纳 K=4 后，扫 K=2/8 找最优并行。等数据量 50000 env-episode
    # 固定 → max_episode=50000/K；base=default（已 batched/4/12500），只翻 n_envs+max_episode 两键。
    # 与 A5 同族（非严格单变量：K 改 update 粒度/RNG），核心读数为墙钟(ms/env-step)+末窗 landing，
    # 参照系为 K=4 的 B2 run（ckpts/_b2_threads1，threads1 坐实 88.3%）。env_per_outer=K 供 compare
    # 按 env-episode 轴对齐。注意 warmup=500 按外层计 → K 变则其占外层比例变（K2=2%/K8=8%），
    # A6 已证 warmup 近中性，此二阶效应不主导 K 效应，报告时标注。
    'K2': {
        'desc': 'K=2 batched rollout 扫参（n_envs 4 -> 2，等数据量 max_episode 25000）',
        'hypothesis': '较低并行：更多 update 步、更小 forward → 墙钟或增、终值或因更新数增多持平/微升',
        'requires_code': False,
        'status': 'completed',
        'multi': True,
        'controls': [(B2_CONTROL, 4)],
        'overrides': {
            'train.rollout_mode': 'batched',
            'train.n_envs': 2,
            'train.max_episode': 25000,   # 50000 env-episode / K=2
        },
        'env_per_outer': 2,
    },
    'K8': {
        'desc': 'K=8 batched rollout 扫参（n_envs 4 -> 8，等数据量 max_episode 6250）',
        'hypothesis': '更高并行：更少 update 步、更大 forward → 墙钟或续降但终值有因更新数不足回落的风险',
        'requires_code': False,
        'status': 'completed',
        'multi': True,
        'controls': [(B2_CONTROL, 4)],
        'overrides': {
            'train.rollout_mode': 'batched',
            'train.n_envs': 8,
            'train.max_episode': 6250,   # 50000 env-episode / K=8
        },
        'env_per_outer': 8,
    },
    # K2 跨 seed 复现臂（2026-11-29 裁决）：deterministic 横评把「K↑→landing↓」推翻为
    # 「K=2 更好、K=4/8 不可分」（doc §8.3 ②），K2 的 +45.0pp（p<0.001）只由 seed=42 单条
    # 轨迹支撑——McNemar 只覆盖状态抽样不确定性，不含训练随机性（§8.5），不足以改默认。
    # 故按同配置（= cfg/ablation/K2.yaml）只换 seed 重训。复现臂不判 PASS/FAIL：唯一变量
    # 是随机种子，优劣走 deterministic 横评（compare 只给跨 seed 的训练窗分布作过程参考）。
    # 跳过 prepare 去重：base='K2' 保证与 seed=42 那条 run 同 cfg，overrides 再显式钉一次。
    'K2s7': {
        'desc': 'K=2 batched rollout 的 seed=7 复现（与 K2 臂同配置）',
        'hypothesis': 'K=2 的 deterministic landing 若跨 seed 稳定，才允许替换默认 K=4',
        'requires_code': False,
        'status': 'completed',
        'multi': True,
        'base': 'K2',
        'frozen_cfg': True,
        'replicate': True,
        'replicate_group': 'K2',
        'seed': 7,
        'controls': [CKPT_ROOT / 'K2', (B2_CONTROL, 4)],
        'overrides': {
            'train.rollout_mode': 'batched',
            'train.n_envs': 2,
            'train.max_episode': 25000,
        },
        'env_per_outer': 2,
    },
    'K2s123': {
        'desc': 'K=2 batched rollout 的 seed=123 复现（与 K2 臂同配置）',
        'hypothesis': '同上：三个 seed 一起看 K=2 的 deterministic landing 分布宽度',
        'requires_code': False,
        'status': 'completed',
        'multi': True,
        'base': 'K2',
        'frozen_cfg': True,
        'replicate': True,
        'replicate_group': 'K2',
        'seed': 123,
        'controls': [CKPT_ROOT / 'K2', (B2_CONTROL, 4)],
        'overrides': {
            'train.rollout_mode': 'batched',
            'train.n_envs': 2,
            'train.max_episode': 25000,
        },
        'env_per_outer': 2,
    },
    # F1 far 桶专项（2026-11-29 预登记，判据见 doc §9）：唯一变量是 _reward() 里
    # 横向通道的逐步权重。机理：x 项现为 x_weight·(1-|x|/300)，把 |x0|=150 修回靶心只值 +0.05/步，
    # 低于扶正的台阶收益 +0.094/步；而 K=2 三个 seed 的 deterministic 失败几乎全落在 x 条款
    # （10/10、25/25、57/57）。0.3 把横向收益抬到 0.15/步，跨过台阶并留 1.6× 余量
    # （不是「最小整数倍」，×2 就够，订正见 doc §9.1）。
    # requires_code 已清零（2026-11-29 实现完）：default.yaml 已新增 reward.x_weight: 0.1
    # （默认值==现行字面量，off 态逐位等价由 tests 钉住）；判定条款与环境转移不动，
    # REWARD_VERSION 保持 1。优劣只看 deterministic 横评（守则 #8），compare 不判 PASS/FAIL。
    'F1': {
        'desc': '横向塑形权重 reward.x_weight 0.1 -> 0.3（far 桶专项，其余逐键不变）',
        'hypothesis': '横向稠密信号弱于扶正是 far 崩盘主因；抬到 0.15/步后 far 桶 x 条款失败例数显著下降',
        'requires_code': False,
        'status': 'planned',
        'key': 'reward.x_weight', 'value': 0.3,
        'doc_ref': '§9（§9.4 三态判据 + §9.5 四道闸口）',
        'controls': [CKPT_ROOT / 'K2', (B2_CONTROL, 4)],
        'env_per_outer': 2,
    },
    # F1 的 seed=123 同配置复现臂——主判据在这一对（doc §9.4-A）：K2s123/best 的 far 只有 11/68，
    # 翻转空间 57 例、统计有功效；K2/best 的 far 60/68 天花板只剩 8 例，seed 42 臂只作不劣化确认。
    # replicate 臂走 multi 分支（write_dossier 需要 overrides），base='F1' 保证与主臂同 cfg。
    'F1s123': {
        'desc': 'F1（x_weight=0.3）的 seed=123 复现，与 F1 同配置、唯一差异 seed',
        'hypothesis': '若 K2s123 的 far 崩盘（11/68）被修复，才说明瓶颈是横向权重而非控制能力',
        'requires_code': False,
        'status': 'planned',
        'multi': True,
        'base': 'F1',
        'replicate': True,
        'replicate_group': 'F1',
        'seed': 123,
        'controls': [CKPT_ROOT / 'K2s123', CKPT_ROOT / 'K2'],
        'overrides': {'reward.x_weight': 0.3},
        'doc_ref': '§9.4-A（主判据在本对：F1s123/best vs K2s123/best 的 far 桶）',
        'env_per_outer': 2,
    },
}


def control_spec(spec):
    """对照组支持 path 或 (path, env_per_outer)；返回统一二元组。"""
    if isinstance(spec, (tuple, list)):
        return Path(spec[0]), int(spec[1])
    return Path(spec), 1


def control_name(path):
    """表格使用短名；K2=当前默认基线（K=2 batched），B2=上一个基线（K=4）的 threads=1 定值参照。"""
    if Path(path) == B2_CONTROL:
        return 'B2'
    if Path(path) == K2_CONTROL:
        return 'K2'
    return Path(path).name


def _set_nested(cfg, dotted_key, value):
    node = cfg
    keys = dotted_key.split('.')
    for k in keys[:-1]:
        node = node[k]
    node[keys[-1]] = value


def _get_nested(cfg, dotted_key):
    node = cfg
    for k in dotted_key.split('.'):
        node = node[k]
    return node


def load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ab_dir(exp):
    return CKPT_ROOT / exp


def prepare(exp, quiet=False):
    """生成单变量 cfg 与实验档案；有 base 时基于上一个实验的 cfg 叠加，保证相对 base 只差一键"""
    meta = EXPERIMENTS[exp]
    if meta.get('status') == 'cancelled':
        sys.exit(f'[error] {exp} 已降级取消：{meta.get("reason", "不再执行")}')
    cfg_path = ABL_CFG_DIR / f'{exp}.yaml'
    # 已终审历史臂的 cfg 是实验定义的一部分，默认迁移后不得按新 default 重写。
    if meta.get('frozen_cfg') and cfg_path.exists():
        if not quiet:
            print(f'[prepare] 历史终审实验，保留冻结配置 {cfg_path.relative_to(ROOT)}')
        return cfg_path
    if meta.get('frozen_cfg') and not meta.get('base'):
        sys.exit(f'[error] {exp} 缺少历史基线配置 {cfg_path}，无法按当前 default 重建')
    base_path = DEFAULT_CFG
    if meta.get('base'):
        base_path = ABL_CFG_DIR / f"{meta['base']}.yaml"
        if not base_path.exists():
            prepare(meta['base'], quiet=True)
    cfg = load_yaml(base_path)
    ABL_CFG_DIR.mkdir(parents=True, exist_ok=True)
    if meta.get('multi'):
        # 结构性实验：同时写多个键（非单变量）
        diffs = []
        for k, v in meta['overrides'].items():
            old = _get_nested(cfg, k)
            _set_nested(cfg, k, v)
            diffs.append(f"{k}: {old} -> {v}")
        if meta.get('replicate'):
            header = (f"# 消融实验 {exp}：{meta['desc']}\n"
                      f"# 由 ablation.py 生成；base：{base_path.name}（同配置复现，唯一差异是 "
                      f"--seed={meta.get('seed')}，不是新变量）\n"
                      f"# 键值：{'；'.join(diffs)}\n"
                      f"# 假设：{meta['hypothesis']}\n")
        else:
            header = (f"# 消融实验 {exp}：{meta['desc']}\n"
                      f"# 由 ablation.py 生成；base：{base_path.name}（结构性改动，非单变量）\n"
                      f"# 差异键：{'；'.join(diffs)}\n"
                      f"# 假设：{meta['hypothesis']}\n")
    else:
        old = _get_nested(cfg, meta['key'])
        _set_nested(cfg, meta['key'], meta['value'])
        header = (f"# 消融实验 {exp}：{meta['desc']}\n"
                  f"# 由 ablation.py 生成；base：{base_path.name}，唯一差异："
                  f"{meta['key']}: {old} -> {meta['value']}\n"
                  f"# 假设：{meta['hypothesis']}\n")
    cfg_path.write_text(header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                        encoding='utf-8')
    if not quiet:
        print(f'[prepare] 已生成 {cfg_path.relative_to(ROOT)}')
    return cfg_path


def write_dossier(exp, cfg_path, cmd):
    """实验档案：规则要求记录的 cfg 副本路径、命令、对照、环境（每次 run 启动时写）"""
    d = ab_dir(exp)
    d.mkdir(parents=True, exist_ok=True)
    dossier = d / 'experiment.md'
    meta = EXPERIMENTS[exp]
    controls = [str(control_spec(c)[0])
                for c in EXPERIMENTS[exp].get('controls', CONTROL_DIRS)
                if control_spec(c)[0].exists()]
    if meta.get('replicate'):
        var_line = (f"- 同配置复现（与 {meta.get('replicate_group', exp)} 臂逐键相同，唯一差异是 "
                    f"`--seed={meta.get('seed')}`，非新变量）："
                    + "；".join(f"`{k}`=`{v}`" for k, v in meta['overrides'].items())
                    + f"（cfg：{cfg_path}）\n")
    elif meta.get('multi'):
        var_line = (f"- 结构性改动（非单变量）："
                    + "；".join(f"`{k}`=`{v}`" for k, v in meta['overrides'].items())
                    + f"（cfg：{cfg_path}）\n")
    else:
        var_line = f"- 单变量：`{meta['key']}` = `{meta['value']}`（cfg：{cfg_path}）\n"
    # 预登记判据的位置：臂可在注册表里指到具体章节（如 F1 → §9），否则沿用通用的 §4；
    # 复现臂的「判据」就是横评本身，不判 PASS/FAIL。
    if meta.get('doc_ref'):
        rule_line = (f"- 判定标准：见 doc/ablation_and_training_optimization.md "
                     f"{meta['doc_ref']}\n")
    elif meta.get('replicate'):
        rule_line = ("- 判定标准：复现臂不跑 PASS/FAIL，优劣走 deterministic 横评"
                     "（doc §5 守则 #8、§8.4 预登记判据）\n")
    else:
        rule_line = "- 判定标准：见 doc/ablation_and_training_optimization.md §4\n"
    entry = (
        f"# 消融实验 {exp}：{meta['desc']}\n\n"
        f"- 假设：{meta['hypothesis']}\n"
        + var_line +
        f"- 启动命令：`{cmd}`\n"
        f"- 启动时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"- Python：{sys.version.split()[0]} @ {sys.executable}\n"
        f"- 对照组：{'；'.join(controls)}\n"
        + rule_line)
    if dossier.exists():
        # 复跑只追加启动记录，不覆盖已归档的终审结论。
        with open(dossier, 'a', encoding='utf-8') as f:
            f.write('\n\n---\n\n' + entry)
    else:
        dossier.write_text(entry, encoding='utf-8')


def run(exp, foreground=False, seed=None, threads=None):
    meta = EXPERIMENTS.get(exp)
    if meta is None:
        sys.exit(f'[error] {exp} 不在注册表（需代码支持的实验请先实现再接入）: '
                 f'{list(EXPERIMENTS)}')
    if meta['requires_code']:
        sys.exit(f'[error] {exp} 需要代码改动先行，注册表中已标注')
    # 复现臂的 seed 是实验定义的一部分（注册表固化），显式 --seed 仍可覆盖
    seed = str(seed if seed is not None else meta.get('seed', '42'))
    cfg_path = prepare(exp)
    save_dir = ab_dir(exp)
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / 'train.py'), '--cfg', str(cfg_path),
           '--save-dir', str(save_dir), '--seed', seed]
    if threads is not None:
        cmd += ['--threads', str(threads)]
    cmd_str = ' '.join(cmd)
    write_dossier(exp, cfg_path, cmd_str)
    if foreground:
        print(f'[run] 前台启动: {cmd_str}')
        subprocess.call(cmd)
        return
    log_path = save_dir / f'{exp}_run.log'
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                cwd=str(ROOT))
    print(f'[run] 后台启动 pid={proc.pid}\n[run] 日志: {log_path}\n'
          f'[run] 进度查询: python ablation.py compare --exp {exp}')


# ---------------- 分析 ----------------

def load_rewards(run_dir):
    """读 rewards.csv → (ep, reward, crash, landing, timeout, steps) 数组；缺文件返回 None

    steps 为 CSV 第 8 列 StepId（envs[0] 的终局步数，以浮点落盘），仅供 F1 的退化闸口 (§9.5-2) 看多窗斜率。
    """
    p = Path(run_dir) / 'rewards.csv'
    if not p.exists():
        return None
    ep, rw, cr, la, to, st = [], [], [], [], [], []
    with open(p, 'r', newline='') as f:
        for row in csv.reader(f):
            if row == CSV_HEADER or not row:
                continue
            ep.append(int(row[0])); rw.append(float(row[1]))
            cr.append(int(row[10])); la.append(int(row[11])); to.append(int(row[12]))
            st.append(float(row[8]))
    order = np.argsort(ep)
    return {'ep': np.array(ep)[order], 'rew': np.array(rw)[order],
            'crash': np.array(cr)[order], 'landing': np.array(la)[order],
            'timeout': np.array(to)[order], 'steps': np.array(st)[order]}


def latest_run_dir(root):
    """run 根目录下最新的 timestamp 子目录（含 rewards.csv）"""
    root = Path(root)
    cands = [d for d in sorted(root.iterdir())
             if d.is_dir() and (d / 'rewards.csv').exists()] if root.exists() else []
    if not cands and (root / 'rewards.csv').exists():
        return root
    return max(cands, key=lambda d: d.name) if cands else None


def to_env_episode_axis(data, env_per_outer):
    """把 batched 外层 episode 映射到 env-episode 轴。

    CSV 每个外层 episode 只记录 envs[0]。ep 乘 K 保留区间左端，避免扰动
    rolling 首达局数；另存 (max_outer_ep+1)×K 作为进度上界，防止 50k 被截断成 45k。
    """
    end = (int(data['ep'].max()) + 1) * env_per_outer
    return {**data, 'ep': data['ep'] * env_per_outer, '_env_end': end}


def window_table(data, max_ep):
    """5000 局窗口的 landing/crash/timeout/reward_mean 摘要"""
    out = []
    for lo in range(0, max_ep, WINDOW):
        m = (data['ep'] >= lo) & (data['ep'] < lo + WINDOW)
        n = int(m.sum())
        if n == 0:
            out.append(None)
            continue
        out.append({'n': n,
                    'landing': float(data['landing'][m].mean()),
                    'crash': float(data['crash'][m].mean()),
                    'timeout': float(data['timeout'][m].mean()),
                    'reward': float(data['rew'][m].mean())})
    return out


def first_rolling(thr, data, width=1000):
    """rolling(width) landing 首次达到 thr 的 episode；未达到返回 None"""
    la = data['landing']
    if len(la) < width:
        return None
    roll = np.convolve(la, np.ones(width) / width, mode='valid')
    idx = np.argmax(roll >= thr) if (roll >= thr).any() else -1
    return int(data['ep'][idx + width - 1]) if idx >= 0 else None


def rolling_window_samples(data, key, width=1000):
    """rolling(width)（单位=CSV 记录，与 first_rolling 同口径）在每个 5000 env-ep 窗口右端的取样

    返回 [(env_episode, 滚动均值), ...]；记录数不足 width 时返回 []。只用于看多窗斜率，
    单点水平会被难度分布带着走（守则 #4）。
    """
    vals = data.get(key)
    if vals is None or len(vals) < width:
        return []
    roll = np.convolve(vals, np.ones(width) / width, mode='valid')
    ep = data['ep'][width - 1:]
    return [(int(e), float(v)) for e, v in zip(ep, roll) if e % WINDOW == 0]


def tb_nonfinite(run_dir):
    """TensorBoard 中两类非有限梯度计数之和；标签缺失（旧 run）返回 None"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(Path(run_dir) / 'runs'), size_guidance={'scalars': 0})
        ea.Reload()
        total = 0
        found = False
        for tag in ('grad/actor_nonfinite_count', 'grad/critic_nonfinite_count'):
            if tag in ea.Tags()['scalars']:
                found = True
                total += int(sum(s.value for s in ea.Scalars(tag)))
        if not found:
            return None, {}
        extra = {}
        for tag, name in (('train/adv_rms', 'adv_rms_p50'), ('train/entropy', 'entropy_mean')):
            if tag in ea.Tags()['scalars']:
                v = np.array([s.value for s in ea.Scalars(tag)])
                extra[name] = float(np.percentile(v, 50)) if 'rms' in name else float(v.mean())
        return total, extra
    except Exception as e:
        print(f'[tb] 读取失败（忽略）: {e}')
        return None, {}


def tb_entropy_tail(run_dir, n=500):
    """train/entropy 末 n 个外层记录的均值（§9.5-3）；标签缺失（旧 run）返回 None"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(Path(run_dir) / 'runs'), size_guidance={'scalars': 0})
        ea.Reload()
        if 'train/entropy' not in ea.Tags()['scalars']:
            return None
        v = np.array([s.value for s in ea.Scalars('train/entropy')])
        return float(v[-n:].mean()) if len(v) else None
    except Exception as e:
        print(f'[tb-entropy] 读取失败（忽略）: {e}')
        return None


def tb_performance(run_dir):
    """读取累计 rollout+update 墙钟与总 env-step，算出全程 ms/env-step。"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(Path(run_dir) / 'runs'), size_guidance={'scalars': 0})
        ea.Reload()
        tags = ea.Tags()['scalars']
        wall = (float(ea.Scalars('train/wallclock_s')[-1].value)
                if 'train/wallclock_s' in tags else None)
        steps = (int(sum(s.value for s in ea.Scalars('train/steps')))
                 if 'train/steps' in tags else 0)
        ms = wall / steps * 1000.0 if wall is not None and steps > 0 else None
        return {'wallclock_s': wall, 'env_steps': steps, 'ms_per_env_step': ms}
    except Exception as e:
        print(f'[tb-performance] 读取失败（忽略）: {e}')
        return {'wallclock_s': None, 'env_steps': 0, 'ms_per_env_step': None}


def tb_wallclock(run_dir):
    """兼容旧调用：返回累计 rollout+update 秒数。"""
    return tb_performance(run_dir)['wallclock_s']


def replicate_members(group):
    """同一配置、不同 seed 的臂集合（含基准臂自身）→ 跨 seed 分布

    返回 [(exp, seed, 末窗 dict 或 None, env-episode 进度上界), ...]；未跑满的 run
    末窗是不满 5000 局的部分窗，调用方需按 end 标注，不得与满训末窗直接同列比较。
    """
    exps = [group] + [e for e, m in EXPERIMENTS.items()
                      if m.get('replicate_group') == group and e != group]
    out = []
    for exp in exps:
        meta = EXPERIMENTS.get(exp, {})
        run_dir = latest_run_dir(ab_dir(exp))
        data = load_rewards(run_dir) if run_dir else None
        if data is None or len(data['ep']) == 0:
            out.append((exp, meta.get('seed', 42), None, 0))
            continue
        axis = to_env_episode_axis(data, meta.get('env_per_outer', 1))
        table = window_table(axis, TARGET_ENV_EPISODES)
        last = None
        for i in range(len(table) - 1, -1, -1):   # window_table 本身不带 lo，这里补上
            if table[i]:
                last = {'lo': i * WINDOW, **table[i]}
                break
        out.append((exp, meta.get('seed', 42), last, int(axis['_env_end'])))
    return out


def replicate_report(exp, meta, t_dir=None):
    """复现臂读数：唯一变量是训练随机性，因此不分优劣，只给跨 seed 分布（守则 #6/#8）"""
    group = meta.get('replicate_group', exp)
    print(f'\n[{exp}] 复现臂：与 {group} 同配置（cfg/ablation/{group}.yaml），'
          f'唯一差异是 seed={meta.get("seed")}——训练随机性不是新变量，本臂不判 PASS/FAIL')
    rows = replicate_members(group)
    for name, seed, last, end in rows:
        if last is None:
            print(f'  {name}（seed={seed}）：无 run，待启动')
            continue
        full = 'yes' if end >= TARGET_ENV_EPISODES else f'no（仅 {end} env-ep）'
        print(f'  {name}（seed={seed}）：末窗 [{last["lo"]},{last["lo"]+WINDOW}) landing='
              f'{last["landing"]*100:.1f}% 跑满={full}')
    # 极差只在“都是满训末窗”的成员之间算，否则会把前期进度的 0% 当成跨 seed 差异
    done = [r for r in rows if r[2] and r[3] >= TARGET_ENV_EPISODES]
    if len(done) >= 2:
        vals = [r[2]['landing'] * 100 for r in done]
        spread = max(vals) - min(vals)
        note = ('——超带：训练窗读数本身就随 seed 不稳，更不能用它排序'
                if spread > NOISE_BAND_PP else '——带内：单次差值不足以解读')
        print(f'  满训成员的跨 seed 训练窗末窗极差 {spread:.1f}pp'
              f'（噪声带 ±{NOISE_BAND_PP:.0f}pp）{note}')
    elif len(rows) > len(done):
        print(f'  跨 seed 对比待补齐：仅 {len(done)}/{len(rows)} 个成员跑满 '
              f'{TARGET_ENV_EPISODES} env-episode（未满者不进入极差计算）')
    if t_dir is not None:
        perf = tb_performance(t_dir)
        if perf['wallclock_s']:
            ms = perf['ms_per_env_step']
            print(f'  本臂总墙钟 {perf["wallclock_s"]:.1f}s'
                  + (f'（{ms:.4f} ms/env-step）' if ms else ''))
    anchor = (f' --states-file {EVAL_STATES_ANCHOR.relative_to(ROOT)}'
              if EVAL_STATES_ANCHOR.exists() else '')
    print(f'  定论走 deterministic 横评：python ablation.py eval --exp {exp} '
          f'--panel default{anchor} --threads 1')
    print('  （--ref 默认取采纳基线 K2；若要配对旧基线 K=4 显式加 --ref B2）')


def f1_gate_report(tdata, tw, main_name, main_w, t_dir, deltas, nf):
    """F1 臂的过程读数（doc §9.5 四道退化闸口）：只出停跑信号，不判 PASS/FAIL

    §9.3-6：x_weight 的优劣全在 deterministic 横评的 far 桶（§9.4），训练窗读数只用来
    在跑错方向时提前止损。四道闸口任一命中才允许中途停跑。
    """
    final = tw[-1] if tw and tw[-1] else None
    cfin = main_w[-1] if main_w and main_w[-1] else None
    # ① timeout 率：悬停刷分先例 timeout=96%，K=2 系 deterministic timeout 全为 0.0%
    to_rate = final['timeout'] if final else None
    gate_to = to_rate is not None and to_rate > 0.10
    # ② rolling1000 平均步数：末 4 个窗右端样本连续 3 次上行，且末值 > 450
    tail = rolling_window_samples(tdata, 'steps')[-4:]
    rising = len(tail) >= 4 and all(tail[i][1] < tail[i + 1][1] for i in range(len(tail) - 1))
    gate_steps = rising and tail[-1][1] > 450.0
    # ③ 策略熵末 500 外层：上限 ln9≈2.197；K=2 系实测 0.83/0.67/0.53，A4 判死先例
    ent = tb_entropy_tail(t_dir, 500)
    gate_ent = ent is not None and ent > 2.00
    # ④ 非有限梯度 > 0 → 无条件立即停
    gate_nf = nf is not None and nf > 0

    to_str = f'{to_rate*100:.1f}%' if to_rate is not None else 'n/a'
    steps_str = (' -> '.join(f'{v:.0f}' for _, v in tail) if tail
                 else 'n/a（不足 1000 条记录）')
    ent_str = f'{ent:.3f}' if ent is not None else 'n/a'

    def mark(flag):
        return '命中' if flag else '未命中'

    print(f'\n[F1 闸口 §9.5] ①timeout 末窗={to_str}（>10% 停）{mark(gate_to)}'
          f' | ②rolling1000 步数 {steps_str}（连续≥3窗上行且末值>450 停）{mark(gate_steps)}'
          f' | ③entropy 末500外层={ent_str}（>2.00 停，上限 ln9≈2.197）{mark(gate_ent)}'
          f' | ④非有限梯度={nf}（>0 即停）{mark(gate_nf)}')
    if final and cfin:
        print(f'  同进度末窗 landing：本臂 {final["landing"]*100:.1f}% vs {main_name} '
              f'{cfin["landing"]*100:.1f}%（Δ={(final["landing"]-cfin["landing"])*100:+.1f}pp）；'
              f'对照 timeout {cfin["timeout"]*100:.1f}%')
    zone = [dd for lo, dd, _ in deltas if 30000 <= lo < 35000]
    if zone and min(zone) < -NOISE_BAND_PP:
        print(f'  [黄灯 §9.5] 决胜区 [30k,35k) 落后 {min(zone):+.1f}pp 超 ±{NOISE_BAND_PP:.0f}pp 带：'
              f'仅黄灯，未命中 ①~④ 就继续跑（A3 教训：落后超带不等于判死）')
    hit = [name for name, flag in (('①timeout', gate_to), ('②步数斜率', gate_steps),
                                   ('③策略熵', gate_ent), ('④非有限梯度', gate_nf)) if flag]
    if hit:
        print(f'  → 命中 {hit}：按 §9.5 可提前停跑，并转 §9.4-C（HARM/FAIL）处置')
    else:
        print('  → 未命中任何闸口：继续跑满 50k，勿据训练窗读数提前停跑（守则 #1）')
    print('  本臂不判 PASS/FAIL（§9.3-6）：优劣走 deterministic 横评 far 桶 p<0.025（§9.4），命令见 §9.6')


def compare(exp, until=None):
    meta = EXPERIMENTS[exp]
    if meta.get('status') == 'cancelled':
        print(f'\n实验臂 {exp}: 已降级取消，未执行。{meta.get("reason", "")}')
        return
    t_root = ab_dir(exp)
    t_dir = latest_run_dir(t_root)
    if t_dir is None:
        if meta.get('replicate'):
            # 基准臂（K2/seed=42）已有数据，复现臂未启动时也该看到跨 seed 表与待办命令
            replicate_report(exp, meta)
            return
        sys.exit(f'[error] 未找到 {exp} 的实验 run（{t_root}），先 run')
    tdata = load_rewards(t_dir)
    env_per_outer = meta.get('env_per_outer', 1)
    tdata = to_env_episode_axis(tdata, env_per_outer)
    ctls = []
    for spec in meta.get('controls', CONTROL_DIRS):
        path, control_k = control_spec(spec)
        d = latest_run_dir(path)
        dd = load_rewards(d) if d else None
        if dd is not None:
            ctls.append((control_name(path), to_env_episode_axis(dd, control_k)))
    if not ctls:
        sys.exit('[error] 未找到对照组数据')

    max_ep = min([tdata['_env_end']] + [d['_env_end'] for _, d in ctls])
    if until:
        max_ep = min(max_ep, until)
    max_ep = int(max_ep // WINDOW * WINDOW)  # 对齐窗口边界
    print(f'\n实验臂 {exp}: {t_dir.relative_to(ROOT)}'
          f'（已录 {len(tdata["ep"])} 个外层 episode，K={env_per_outer}）')
    for name, d in ctls:
        print(f'对照 {name}: 已录 {len(d["ep"])} 条 CSV 记录')
    print(f'公共进度上界: {max_ep} env-episode\n')

    tw = window_table(tdata, max_ep)
    cws = [(name, window_table(d, max_ep)) for name, d in ctls]
    main_name, main_w = cws[0]
    print(f'窗口          | 实验臂 landing | {main_name} | Δ(pp)'
          + ''.join(f' | {n[-6:]} Δ(pp)' for n, _ in cws[1:]))
    deltas = []
    for i, t in enumerate(tw):
        lo = i * WINDOW
        if t is None or main_w[i] is None:
            continue
        d0 = (t['landing'] - main_w[i]['landing']) * 100
        deltas.append((lo, d0, t))
        line = (f'[{lo:5d},{lo+WINDOW:5d}) | {t["landing"]*100:8.1f}%      '
                f'| {main_w[i]["landing"]*100:8.1f}%    | {d0:+6.1f}')
        for name, w in cws[1:]:
            line += f' | {(t["landing"]-w[i]["landing"])*100:+7.1f}' if w[i] else ' |    n/a'
        print(line)
    if not deltas:
        print('[verdict] 公共进度不足，等待更长训练后再比')
        if meta.get('replicate'):
            # 复现臂前期也要看到跨 seed 分布（否则只剩一行「进度不足」）
            replicate_report(exp, meta, t_dir)
        return

    for name, d in ctls:
        ea_, eb_ = first_rolling(0.4, tdata), first_rolling(0.4, d)
        print(f'rolling1000 landing 首达 40%: 实验臂 {ea_} 局 vs {name} {eb_} 局')

    nf, extra = tb_nonfinite(t_dir)
    print(f'非有限梯度合计: {nf}；TB 观测: {extra or "（新标签仅实验臂具备）"}')

    early = [dd for lo, dd, _ in deltas if lo < 15000]
    ok_win = all(dd >= -2.0 for _, dd, _ in deltas)
    if exp == 'A1':
        verdict = ('PASS' if (nf == 0 and ok_win and np.mean(early) > 2.0)
                   else 'FAIL' if (nf or np.mean(early) <= 2.0 or not ok_win)
                   else 'INCONCLUSIVE')
        progress_note = '，不足 15k 时结论仅供参考' if max_ep < 15000 else ''
        print(f'\n[verdict A1] 前15k窗口平均Δ={np.mean(early):+.1f}pp，'
              f'最差窗Δ={min(d[1] for d in deltas):+.1f}pp，非有限梯度={nf} → {verdict}'
              f'（公共进度 {max_ep}{progress_note}）')
    # A1b 判定（修订版）：变量只在 lr 分岔点（实测 ≥30k）后起作用，判定窗口收缩到尾部；
    # 惰性段（[5k,30k)）不问责，只核验落后单调收窄且未超噪声带（-40pp）
    elif exp == 'A1b':
        late = [dd for lo, dd, _ in deltas if lo >= 30000]
        final = tw[-1] if tw and tw[-1] else None
        early = [dd for lo, dd, _ in deltas if 5000 <= lo < 30000]
        early_ok = (not early) or (early[-1] >= early[0] and min(early) >= -40.0)
        late_str = f'{np.mean(late):+.1f}pp' if late else 'n/a（未进入≥30k判定窗）'
        msg = (f'\n[verdict A1b] 尾窗(≥30k)平均Δ vs A1={late_str}，'
               f'末窗 landing={final["landing"]*100 if final else 0:.1f}%，'
               f'早程落后收窄={early_ok}，非有限梯度={nf}')
        if max_ep >= TARGET_ENV_EPISODES and late and final:
            verdict = ('PASS' if (nf == 0 and np.mean(late) >= 5.0
                                  and final['landing'] >= 0.85 and early_ok)
                       else 'FAIL')
            print(msg + f' → {verdict}（PASS 需：尾窗Δ≥+5pp 且末窗≥85% 且早程收窄未超-40pp）')
        else:
            print(msg + '（公共进度不足 50k，暂不定判）')

    # A4 判定（终审）：唯一变量 ent_coef=100。机制判死信号——策略熵钉在上限 ln9≈2.197
    # （近似均匀随机、从不收敛）+ 全程 landing 贴零（本臂 23.9k 局 landing 0%，同进度
    # 落后对照 −47.5pp 远超 ±35pp 噪声带）。两者同时成立即 FAIL（非实现 bug：非有限梯度=0）。
    elif exp == 'A4':
        ent = extra.get('entropy_mean')
        ent_str = f'{ent:.3f}' if ent is not None else 'n/a'
        arm_landing = float(tdata['landing'].mean()) * 100
        degenerate = ent is not None and ent >= 2.15  # 距上限 ln9≈2.197 不足 0.05
        verdict = 'FAIL' if (degenerate and arm_landing < 1.0) else 'INCONCLUSIVE'
        print(f'\n[verdict A4] 实验臂全程 landing={arm_landing:.1f}%，train/entropy 均值={ent_str}'
              f'（上限 ln9≈2.197），非有限梯度={nf} → {verdict}'
              f'（FAIL 条件：熵钉上限≥2.15 且 landing≈0，即 ent_coef 过大压制学习信号；'
              f'本臂 23.9k 局机制已判死，提前停跑未跑满 50k）')

    elif exp == 'A3':
        adv = extra.get('adv_rms_p50')
        adv_str = f'{adv:.3f}' if adv is not None else 'n/a'
        arm_landing = float(tdata['landing'].mean()) * 100
        # 生效核验：归一化后 adv_rms 应从 ~1e2 降到 ~1（否则开关未起作用=实现错误）
        effective = adv is not None and adv < 5.0
        final = tw[-1] if tw and tw[-1] else None
        cfin = main_w[-1] if main_w and main_w[-1] else None
        msg = (f'\n[verdict A3] train/adv_rms 中位数={adv_str}（生效应 ~1，基线/A4 ~1e2），'
               f'实验臂全程 landing={arm_landing:.1f}%，非有限梯度={nf}')
        if not effective:
            print(msg + '\n[警告 A3] adv_rms 未降到 ~1，疑似归一化未生效——先排查实现，勿据此下结论')
        elif max_ep >= TARGET_ENV_EPISODES and final and cfin:
            d0 = (final['landing'] - cfin['landing']) * 100
            verdict = 'PASS' if d0 >= 0 else 'FAIL'
            print(msg + f'\n[终审 A3] 末窗 [45k,50k) landing 实验臂 {final["landing"]*100:.1f}% '
                  f'vs {main_name} {cfin["landing"]*100:.1f}%（Δ={d0:+.1f}pp）→ {verdict}'
                  f'（2026-11-22 实测 FAIL：57.7% vs 83%，首达40%慢2.2×、best/eval 均不占优；'
                  f'归一化在本任务拖慢收敛，不取代 A1b）')
        else:
            print(msg + '（未跑满 50k，暂不定终判，中期全 PASS 不代表终局，守则 #1）')

    # A5 batched rollout（结构性改动，非严格单变量）：终判看真实末窗 landing + 实测墙钟。
    elif exp == 'A5':
        final = tw[-1] if tw and tw[-1] else None
        cfin = main_w[-1] if main_w and main_w[-1] else None
        perf = tb_performance(t_dir)
        wall, ms = perf['wallclock_s'], perf['ms_per_env_step']
        speedup = SEQ_BENCHMARK_MS_PER_ENV_STEP / ms if ms else None
        wall_str = f'{wall:.2f}' if wall is not None else 'n/a'
        ms_str = f'{ms:.4f}' if ms is not None else 'n/a'
        speed_str = f'{speedup:.2f}' if speedup is not None else 'n/a'
        msg = (f'\n[verdict A5] 结构性改动（batched rollout），非严格单变量：'
               f'总墙钟={wall_str}s，{ms_str} ms/env-step，对 sequential benchmark {speed_str}×')
        if max_ep >= TARGET_ENV_EPISODES and final and cfin:
            d0 = (final['landing'] - cfin['landing']) * 100
            verdict = ('PASS' if (nf == 0 and d0 >= 0 and speedup is not None and speedup >= 1.5)
                       else 'FAIL' if (nf or d0 < 0 or (speedup is not None and speedup < 1.5))
                       else 'INCONCLUSIVE')
            print(msg + f'\n[终审 A5] 末窗 [45k,50k) landing 实验臂 {final["landing"]*100:.1f}% '
                  f'vs {main_name} {cfin["landing"]*100:.1f}%（Δ={d0:+.1f}pp）→ {verdict}'
                  f'（采纳双条件：终值不低于基线且墙钟至少 1.5×；非有限梯度={nf}）')
        else:
            print(msg + '\n[A5] env-episode 公共进度不足，暂不定终审，守则 #1：中期全 PASS 不代表终局')

    elif exp == 'A6':
        final = tw[-1] if tw and tw[-1] else None
        cfin = main_w[-1] if main_w and main_w[-1] else None
        tail3 = deltas[-3:]
        if max_ep >= TARGET_ENV_EPISODES and final and cfin:
            d0 = (final['landing'] - cfin['landing']) * 100
            no_regression = all(dd >= 0 for _, dd, _ in tail3)
            verdict = 'REMOVE' if (nf == 0 and no_regression) else 'KEEP'
            tail_str = ', '.join(f'{dd:+.1f}' for _, dd, _ in tail3)
            print(f'\n[终审 A6] 末窗 [45k,50k) landing 实验臂 {final["landing"]*100:.1f}% '
                  f'vs {main_name} {cfin["landing"]*100:.1f}%（Δ={d0:+.1f}pp）；'
                  f'尾三窗Δ={tail_str}pp → {verdict}'
                  f'（删档需证明尾段无劣化；带内同向回落不定罪有害，但举证不足仍保留 warmup）')
        else:
            print('\n[A6] env-episode 公共进度不足，暂不定终审')

    elif exp in ('K2', 'K8'):
        final = tw[-1] if tw and tw[-1] else None
        cfin = main_w[-1] if main_w and main_w[-1] else None
        perf = tb_performance(t_dir)
        main_path, _ = control_spec(meta['controls'][0])
        cperf = tb_performance(main_path)
        speedup = (cperf['wallclock_s'] / perf['wallclock_s']
                   if perf['wallclock_s'] and cperf['wallclock_s'] else None)
        sweep = {}
        for label, root, k in (('K2', ab_dir('K2'), 2), ('K4', B2_CONTROL, 4),
                               ('K8', ab_dir('K8'), 8)):
            run_dir = latest_run_dir(root)
            data = load_rewards(run_dir) if run_dir else None
            if data is not None:
                data = to_env_episode_axis(data, k)
                if data['_env_end'] >= TARGET_ENV_EPISODES:
                    table = window_table(data, TARGET_ENV_EPISODES)
                    if table and table[-1]:
                        sweep[label] = table[-1]['landing'] * 100
        monotonic = (len(sweep) == 3 and sweep['K2'] > sweep['K4'] > sweep['K8'])
        sweep_str = ' / '.join(f'{label}={value:.1f}%' for label, value in sweep.items())
        print(f'\n[K扫参] 末窗 landing: {sweep_str or "n/a"}；K↑→landing↓={monotonic}')
        if max_ep >= TARGET_ENV_EPISODES and final and cfin:
            d0 = (final['landing'] - cfin['landing']) * 100
            faster = speedup is not None and speedup > 1.0
            within_band = d0 >= -NOISE_BAND_PP
            if speedup is None:
                verdict = 'INCONCLUSIVE'
            elif exp == 'K2':
                verdict = 'REJECT' if not faster else 'CANDIDATE'
            else:
                verdict = 'CANDIDATE_NOT_ADOPTED' if (faster and within_band and monotonic) else 'REJECT'
            speed_str = f'{speedup:.2f}×' if speedup is not None else 'n/a'
            if exp == 'K2':
                note = ('训练窗口径判 K2 慢于 K4 不划算；2026-11-29 跨 seed deterministic '
                        '终审推翻该结论，已采纳 K=2 为新默认（B3），见 doc §8.6')
            else:
                note = (f'K8 虽更快且差异在 ±{NOISE_BAND_PP:.0f}pp 带内，但三点单调下行且 '
                        'update 数减半 → K=8 出局，见 doc §8.3')
            print(f'[终审 {exp}] 末窗 landing {final["landing"]*100:.1f}% vs K4 '
                  f'{cfin["landing"]*100:.1f}%（Δ={d0:+.1f}pp）；墙钟速度 {speed_str} → {verdict}'
                  f'（{note}）')
        else:
            print(f'\n[{exp}] env-episode 公共进度不足，暂不定终审')

    # F1 far 桶专项（doc §9）：只出退化闸口，不判 PASS/FAIL（§9.3-6）
    elif exp in ('F1', 'F1s123'):
        f1_gate_report(tdata, tw, main_name, main_w, t_dir, deltas, nf)
        if meta.get('replicate'):
            # 复现臂还要叠上跨 seed 分布表（F1s123 是主判据所在的那一对）
            replicate_report(exp, meta, t_dir)

    # 复现臂：唯一变量是训练随机性，不分优劣，只报跨 seed 分布（doc §5 守则 #6/#8）
    elif meta.get('replicate'):
        replicate_report(exp, meta, t_dir)

    # A2 已降级；其余历史臂按各自预登记规则自动核验。


# ---------------- deterministic 横评（委托 eval_ckpts.py） ----------------

def eval_rows_for(exp, summaries):
    """档案该记哪几行：臂自身 + 注册表里显式固化的对照组

    按 run 目录匹配而不是按短名：同一目录在默认面板里叫 B2/Nov21，在 control_name 里
    叫 20261123213554/20261121204421，靠名字对齐会漏行。
    """
    wanted = set()
    for spec in [ab_dir(exp)] + list(EXPERIMENTS[exp].get('controls', CONTROL_DIRS)):
        path, _ = control_spec(spec)
        wanted.add(str(path))
        run_dir = latest_run_dir(path)
        if run_dir:
            wanted.add(str(run_dir))
    return [s for s in summaries if str(s['meta'].get('run_dir')) in wanted]


def eval_dossier_entry(exp, result, ns):
    """把横评读数写成档案追加段（与 compare 的训练窗判定互补，不覆盖已有结论）"""
    from eval_ckpts import ALPHA, BUCKET_EDGES, fmt_p, mcnemar_exact, paired_counts

    summaries, ref = result['summaries'], result['ref']
    rows = eval_rows_for(exp, summaries)
    if not rows:
        return None
    own = [s for s in rows if str(s['meta']['run_dir']).startswith(str(ab_dir(exp)))]
    ref_note = ''
    if ref is None or not any(s is ref for s in rows):
        # --ref 不在面板（如 --panel none 只评臂+对照）时退化为本臂的注册表主对照，
        # 否则档案里整列 n/a，配对检验等于没做。
        ctrls = [s for s in rows if not any(s is o for o in own)]
        if ctrls:
            # 主对照 = 注册表 controls 的第一个（与 compare 的主对照同一选择）
            primary = [str(control_spec(c)[0])
                       for c in EXPERIMENTS[exp].get('controls', CONTROL_DIRS)]

            def _rank(s):
                rd = str(s['meta']['run_dir'])
                return primary.index(rd) if rd in primary else len(primary)

            top = min(_rank(s) for s in ctrls)
            pool = [s for s in ctrls if _rank(s) == top]
            alt = next((s for s in pool if s['meta']['ckpt'] == 'best'), pool[0])
            ref_note = (f'- 注：--ref `{ns.ref}` 不在本次面板，配对参照退化为本臂主对照 '
                        f'{alt["name"]}/{alt["meta"]["ckpt"]}')
            ref = alt
    out_dir = Path(result['out_dir'])
    rel_out = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    ref_tag = f'{ref["name"]}/{ref["meta"]["ckpt"]}' if ref is not None else '无'
    lines = [
        f'## deterministic 横评（eval_ckpts.py，{time.strftime("%Y-%m-%d %H:%M:%S")}）',
        '',
        f'- 固定状态集：{rows[0]["n"]} 个初始状态（states-seed={ns.states_seed}），'
        f'所有 ckpt 跑同一组 → 配对可比；产物 `{rel_out}`',
        f'- 口径：deterministic argmax / device={ns.device} / threads={ns.threads}，'
        f'与本文上方的训练窗读数（带探索）不同源、不可互替；参照 {ref_tag}',
    ]
    if ref_note:
        lines.append(ref_note)
    lines += [
        '',
        f'| Run/ckpt | landing% | 95% CI | near | mid | far | 训练窗末窗 | Δ vs {ref_tag} (pp) | McNemar p |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for s in sorted(rows, key=lambda x: -x['landing']):
        b = s['buckets']
        tw = s['meta']['train_last_window']
        if s is ref or ref is None:
            dstr = pstr = '参照' if s is ref else 'n/a'
        else:
            n_b, n_c, _both, _neither = paired_counts(s['flags'], ref['flags'])
            dstr = f'{(s["landing"] - ref["landing"]) * 100:+.1f}'
            pstr = fmt_p(mcnemar_exact(n_b, n_c))
        lines.append(
            f"| {s['name']}/{s['meta']['ckpt']} | {s['landing'] * 100:.1f}% | "
            f'{s["ci"][0] * 100:.1f}-{s["ci"][1] * 100:.1f}% | '
            f'{b["near"]["land"] * 100:.1f}% | {b["mid"]["land"] * 100:.1f}% | '
            f'{b["far"]["land"] * 100:.1f}% | '
            + (f"{tw['landing'] * 100:.1f}%" if tw else 'n/a')
            + f' | {dstr} | {pstr} |')
    if own:
        best_own = max(own, key=lambda x: x['landing'])
        far = best_own['buckets']['far']['land']
        if ref is not None and best_own is not ref:
            n_b, n_c, _both, _neither = paired_counts(best_own['flags'], ref['flags'])
            p = mcnemar_exact(n_b, n_c)
            tail = ('显著' if p <= ALPHA else f'不显著（p={fmt_p(p)}，单 seed 配对样本不足）')
            lines.append(
                f"- 读数：{best_own['name']}/{best_own['meta']['ckpt']} landing "
                f"{best_own['landing'] * 100:.1f}% vs 参照 {ref['name']}/{ref['meta']['ckpt']} "
                f"{ref['landing'] * 100:.1f}%（Δ={(best_own['landing'] - ref['landing']) * 100:+.1f}pp，"
                f"本 run 独成 {n_b} / 参照独成 {n_c} → {tail}）；"
                f"远桶 |x0|>={BUCKET_EDGES[1]:.0f}m landing {far * 100:.1f}%")
        else:
            lines.append(f"- 读数：{best_own['name']}/{best_own['meta']['ckpt']} landing "
                         f"{best_own['landing'] * 100:.1f}%（无参照可配对）")
    lines.append('- 其余逐 run 明细（逐状态 outcome / 归因 / best vs latest）见产物目录的 report.md')
    return '\n'.join(lines)


def append_dossier(exp, block):
    """档案只追加不覆盖（与 write_dossier 的复跑约定一致）"""
    d = ab_dir(exp)
    d.mkdir(parents=True, exist_ok=True)
    dossier = d / 'experiment.md'
    prev = dossier.read_text(encoding='utf-8') if dossier.exists() else ''
    sep = '\n\n---\n\n' if prev.strip() else ''
    dossier.write_text(prev.rstrip('\n') + sep + block.rstrip('\n') + '\n', encoding='utf-8')
    return dossier


def run_eval(args):
    """eval 子命令：横评本体在 eval_ckpts.py（懒导入，两边互相引用不会循环 import）"""
    import eval_ckpts

    exps = list(args.exp or [])
    for exp in exps:
        if exp not in EXPERIMENTS:
            sys.exit(f'[error] {exp} 不在消融注册表: {sorted(EXPERIMENTS)}')
    panel = args.panel
    if panel == 'auto':
        # 给了臂就只评「臂 + 其注册表对照」，与 compare 的对照选择一致；不给则跑满训面板
        panel = 'none' if exps else 'default'
    ns = argparse.Namespace(
        cfg=str(args.cfg), panel=panel, exp=exps, runs=args.runs, ckpt=args.ckpt,
        ref=args.ref, pairwise=args.pairwise, states=args.states,
        states_seed=args.states_seed, states_file=args.states_file, limit=args.limit,
        out=args.out, device=args.device,
        threads=args.threads if args.threads is not None else 1, dry_run=args.dry_run)
    result = eval_ckpts.main(ns)
    if result is None or not exps:
        return
    for exp in exps:
        block = eval_dossier_entry(exp, result, ns)
        if block is None:
            print(f'[eval] {exp}：面板里没有匹配到该臂/其对照的 run，未回写档案')
            continue
        print(f'[eval] 已追加读数到 {append_dossier(exp, block).relative_to(ROOT)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('action', choices=['prepare', 'run', 'compare', 'eval'])
    ap.add_argument('--exp', nargs='*', default=[], choices=sorted(EXPERIMENTS),
                    help='实验 ID；prepare/run/compare 需恰好一个，eval 可多个或不给（不给=默认横评面板）')
    ap.add_argument('--foreground', action='store_true', help='run 时前台阻塞执行')
    ap.add_argument('--seed', default=None,
                    help='实验臂随机种子（默认 42；复现臂如 K2s7 默认取注册表固化的 seed）')
    ap.add_argument('--threads', type=int, default=None,
                    help='run 时透传 train.py --threads（不传则用默认线程，与既有对照 run 条件一致）；'
                         'eval 不传则用 threads=1 的 B2 口径')
    ap.add_argument('--until', type=int, default=None, help='compare 公共进度上界（env-episode）')
    # 以下仅 eval 使用
    ap.add_argument('--cfg', default=DEFAULT_CFG, help='eval：读 train.max_steps')
    ap.add_argument('--panel', default='auto', choices=['auto', 'default', 'none'],
                    help='eval：面板（auto=有 --exp 时只评臂+注册表对照，否则用默认满训面板）')
    ap.add_argument('--runs', default=None, help='eval：额外 name=path 追加进面板')
    ap.add_argument('--ckpt', default='both', choices=['best', 'latest', 'both'],
                    help='eval：默认双评，顺带跑 best vs latest 的 winner\'s curse 检验')
    ap.add_argument('--ref', default='K2',
                    help='eval：McNemar 参照（默认当前采纳基线 K2/K=2；none 关闭配对）')
    ap.add_argument('--pairwise', default='ref', choices=['ref', 'all'])
    ap.add_argument('--states', type=int, default=200, help='eval：固定状态集容量')
    ap.add_argument('--states-seed', type=int, default=42, help='eval：状态集种子（跨轮次可比）')
    ap.add_argument('--states-file', default=None, help='eval：复用已固化的状态集 csv')
    ap.add_argument('--limit', type=int, default=None, help='eval：只跑前 N 个状态（联调）')
    ap.add_argument('--out', default=None, help='eval：产物目录，默认 ckpts/eval/<时间戳>')
    ap.add_argument('--device', default='cpu', help='eval：默认 cpu，保证跨轮次可比')
    ap.add_argument('--dry-run', action='store_true', help='eval：只盘点面板与预算，不跑 rollout')
    args = ap.parse_args()
    if args.action != 'eval' and len(args.exp) != 1:
        ap.error(f'{args.action} 需要且仅需要一个 --exp')
    if args.action == 'eval':
        run_eval(args)
    elif args.action == 'prepare':
        prepare(args.exp[0])
    elif args.action == 'run':
        run(args.exp[0], foreground=args.foreground, seed=args.seed, threads=args.threads)
    else:
        compare(args.exp[0], until=args.until)


if __name__ == '__main__':
    main()
