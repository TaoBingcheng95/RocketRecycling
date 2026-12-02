"""固定状态集配对横评：把 ckpt 排序从「带探索的训练窗读数」拉回 deterministic 部署口径

独立使用：
  python eval_ckpts.py                                   # 默认面板 x best.pt x 200 个固定初始状态
  python eval_ckpts.py --ckpt both --pairwise all        # best/latest 双评 + 全矩阵配对检验
  python eval_ckpts.py --dry-run                         # 只盘点面板与训练预算，不跑 rollout
纳入消融流程：
  python ablation.py eval --exp A1b                      # 自动解析实验臂 + 注册表对照组
  python ablation.py eval --panel default --ref K2       # 走同一个入口跑全面板

方法论（对应 doc/ablation_and_training_optimization.md §8）四条硬约束：
1. 固定状态集：所有 ckpt 跑同一组初始状态（由 Rocket._random_state 真实分布 + states-seed 决定），
   于是 ckpt 之间的比较是配对的（paired），可以用 McNemar 精确检验而非只看百分比差。
2. 分桶：按 |x0| 分 near/mid/far。总体 landing% 会被「易例」稀释，近桶满分、远桶崩盘的策略
   与均匀合格的策略在总分上无法区分，而部署时恰恰是远桶决定任务是否真的成立。
3. 配对检验：以 --ref（默认当前采纳基线 K2，即 B3 采纳后的 K=2 默认）为基准做精确二项 McNemar，并按比较次数做
   Bonferroni 修正；同时给 overall 与三个桶各自的 p 值。
4. 归因：终局原因直接读 env 的判定条款（与 _is_landed/_is_crashed 共用 LANDING_* 常量），
   区分「死于撞地速度 v」「死于偏出靶区 x」「死于姿态」「飞出边界」「超时」，
   并保留训练窗末窗、mean return、best_eval_return 三对照，用来识别「会刷分 ≠ 会着陆」。

只读脚本：不进梯度、不改环境动力学、不写任何 ckpt；产物落在 ckpts/eval/<时间戳>/。
"""
import argparse
import copy
import csv
import hashlib
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from src.rocket import Rocket, REWARD_VERSION
from src.policy import ActorCritic
from src.utils import resolve_device, check_state_scale
from ablation import (CONTROL_DIRS, EXPERIMENTS, WINDOW, ab_dir, control_name,
                      control_spec, latest_run_dir, load_rewards, to_env_episode_axis,
                      window_table)

ROOT = Path(__file__).resolve().parent

# 分桶边界：near = 初始即落在着陆靶区内（|x| < env.target_r，默认 50 m），
# far = 需要横向机动 >=100 m 才能进靶区。初始 x 的取值域是 [-150, 150]
# （Rocket._random_state: xc +/- x_range/4），故三桶量级均衡。
BUCKET_EDGES = (50.0, 100.0)
BUCKET_NAMES = ('near', 'mid', 'far')
ALPHA = 0.05
DEFAULT_STATES_SEED = 42
DEFAULT_N_STATES = 200


# ---------------- 面板（run 目录 -> 短名） ----------------

def default_panel():
    """默认横评面板：满训 run 全集（当前采纳基线 K2 + 历史基线 + 全部消融臂）"""
    entries = [
        ('Sept145756', ROOT / 'ckpts' / '20260920145756'),
        ('Sept184605', ROOT / 'ckpts' / '20260920184605'),
        ('Nov21', ROOT / 'ckpts' / '20261121204421'),
        ('A5default', ROOT / 'ckpts' / '20261129125220'),
        ('B2', ROOT / 'ckpts' / '_b2_threads1'),
        ('A1', ab_dir('A1')),
        ('A1b', ab_dir('A1b')),
        ('A3', ab_dir('A3')),
        ('A4', ab_dir('A4')),
        ('A5', ab_dir('A5')),
        ('A6', ab_dir('A6')),
        ('K2', ab_dir('K2')),
        # K=2 跨 seed 复现臂（doc §8.4 裁决）：跑满后自动进面板，未启动时解析阶段直接跳过
        ('K2s7', ab_dir('K2s7')),
        ('K2s123', ab_dir('K2s123')),
        ('K8', ab_dir('K8')),
        # F1 far 桶专项臂（doc §9 预登记，planned）：未开跑时解析阶段直接跳过，不影响其余面板
        ('F1', ab_dir('F1')),
        ('F1s123', ab_dir('F1s123')),
    ]
    return entries


def panel_from_exps(exps):
    """从 ablation 注册表解析「实验臂 + 其显式固化的对照组」，让横评口径与 compare 一致"""
    entries = []
    for exp in exps:
        if exp not in EXPERIMENTS:
            sys.exit(f'[error] {exp} 不在消融注册表: {sorted(EXPERIMENTS)}')
        meta = EXPERIMENTS[exp]
        entries.append((exp, ab_dir(exp)))
        for spec in meta.get('controls', []):
            path, _ = control_spec(spec)
            name = control_name(path)
            if not any(name == n for n, _ in entries):
                entries.append((name, path))
    return entries


def parse_runs(text):
    """--runs name=path,name2=path2：path 可以是 run 根目录（自动取最新 timestamp 子目录）"""
    out = []
    for chunk in (text or '').split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        if '=' not in chunk:
            sys.exit(f'[error] --runs 需要 name=path 形式，收到 "{chunk}"')
        name, path = chunk.split('=', 1)
        p = Path(path.strip())
        # 统一成 ROOT 下的绝对路径：否则与注册表里的键（绝对）对不上，K 换算会退化成 1
        out.append((name.strip(), p if p.is_absolute() else ROOT / p))
    return out


def resolve_panel(args):
    """按优先级合并面板：--runs > --exp > --panel；同名后者覆盖前者"""
    entries = []
    if args.panel and args.panel != 'none':
        if args.panel == 'default':
            entries += default_panel()
        else:
            sys.exit(f'[error] 未知面板 {args.panel}（可选 default/none）')
    if args.exp:
        entries += panel_from_exps(args.exp)
    if args.runs:
        entries += parse_runs(args.runs)
    if not entries:
        sys.exit('[error] 面板为空：用 --panel default / --exp / --runs 指定要评测的 run')

    # 同一个 run 目录可能既出现在默认面板（短名 B2/Nov21）又出现在注册表对照里
    # （control_name 给的是目录名 20261121204421），按解析后的 run 目录去重并统一取短名，
    # 否则会出现同一权重被评两遍、表里两个名字打架。
    aliases = {str(latest_run_dir(root) or root): name for name, root in default_panel()}
    seen, resolved = set(), []
    for _name, root in entries:
        root = Path(root)
        if not root.is_absolute():
            root = ROOT / root
        run_dir = latest_run_dir(root)
        if run_dir is None:
            print(f'[panel] 跳过 {_name}: {root} 下未找到 run（缺 rewards.csv）')
            continue
        key = str(run_dir)
        if key in seen:
            continue
        seen.add(key)
        resolved.append((aliases.get(key, _name), root, run_dir))
    return resolved


# ---------------- 固定状态集 ----------------

def build_state_set(env, n, seed, states_file=None):
    """生成（或复用）n 个固定初始状态：走真实 _random_state 分布，只由 seed 决定。

    先 env.reset() 再覆盖 env.state，是为了复用 reset() 的全部副作用（缓冲区、
    终局标志、step_id），避免本脚本另写一份 reset 而与未来改动漂移。
    """
    if states_file:
        p = Path(states_file)
        if not p.exists():
            sys.exit(f'[error] --states-file 不存在: {p}')
        with open(p, 'r', newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r.get('state_id')]
        states = [{k: float(v) for k, v in r.items() if k not in ('state_id', 'bucket')}
                  for r in rows]
        print(f'[states] 复用 {p}（{len(states)} 个初始状态）')
        return states
    py_rng = random.getstate()
    try:
        random.seed(seed)
        states = []
        for _ in range(n):
            env.reset()
            states.append(copy.deepcopy(env.state))
        return states
    finally:
        random.setstate(py_rng)


def save_states(path, states):
    fields = ['x', 'y', 'vx', 'vy', 'theta', 'vtheta', 'phi', 'f', 'step_id']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['state_id', 'x0', 'bucket'] + fields)
        for i, s in enumerate(states):
            w.writerow([i, s['x'], bucket_of(s['x'])] + [s[k] for k in fields])


def bucket_of(x0):
    ax = abs(float(x0))
    if ax < BUCKET_EDGES[0]:
        return 'near'
    if ax < BUCKET_EDGES[1]:
        return 'mid'
    return 'far'


def set_initial_state(env, state):
    """把 env 摆到指定初始状态并返回归一化观测（与 reset() 同口径）"""
    env.reset()
    env.state = copy.deepcopy(state)
    env.latest_state = env.state.copy()
    return env._flatten(env.state)


# ---------------- 统计工具 ----------------

def wilson_ci(k, n, z=1.96):
    """landing% 的 Wilson 95% 区间（二项比例下界不为负的常规做法）"""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b, c):
    """配对二分类精确检验（McNemar 双侧精确二项）。

    b/c 为两个不一致计数（A 成 B 败 / A 败 B 成），原假设下二者服从 Bin(b+c, 0.5)。
    p = min(1, 2 * P(X <= min(b, c)))，X~Bin(b+c, 0.5)；递推求概率避免大整数溢出。
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    term = 0.5 ** n          # P(X=0)
    tail = term
    for i in range(k):
        term *= (n - i) / (i + 1)
        tail += term
    return min(1.0, 2.0 * tail)


def paired_counts(flags_a, flags_b):
    """返回 (a_only, b_only, both, neither)，flags 为 {state_id: 0/1}"""
    keys = set(flags_a) & set(flags_b)
    a_only = sum(1 for k in keys if flags_a[k] and not flags_b[k])
    b_only = sum(1 for k in keys if flags_b[k] and not flags_a[k])
    both = sum(1 for k in keys if flags_a[k] and flags_b[k])
    return a_only, b_only, both, len(keys) - both - a_only - b_only


def spearman(xs, ys):
    """秩相关（自实现，含并列均值秩），用于看 return 类指标与 landing 是否同向"""
    if len(xs) < 3:
        return float('nan')

    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = np.array(ranks(xs), dtype=float), np.array(ranks(ys), dtype=float)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float('nan')
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


# ---------------- 单 ckpt 评测 ----------------

def classify_outcome(env):
    """终局归因：标签与 _is_landed/_is_crashed 的条款同源（经 touchdown_report）"""
    if env.already_landing:
        return 'landing', ['landing']
    if env.already_timeout:
        return 'timeout', ['timeout']
    s = env.state
    labels = []
    if s['y'] >= env.y_max - env.H / 2:
        labels.append('out_top')          # 向上飞出仿真范围
    if s['x'] <= env.x_min or s['x'] >= env.x_max:
        labels.append('out_side')         # 横向飞出仿真范围
    rep = env.touchdown_report()
    if rep['touchdown']:
        labels += [name for name, _v, _l, ok in rep['clauses'] if not ok]
    if not labels:
        labels = ['unspecified']
    return 'crash:' + '+'.join(labels), labels


def rollout_state(net, env, state, max_steps):
    """deterministic argmax 单局：与 inference.py / train.evaluate() 同一动作路径"""
    obs = set_initial_state(env, state)
    total, steps = 0.0, 0
    for _ in range(max_steps):
        action, *_ = net.get_action(obs, deterministic=True)
        obs, reward, done = env.step(action)
        total += float(reward)
        steps += 1
        if done:
            break
    outcome, clauses = classify_outcome(env)
    s = env.state
    v = float(np.hypot(s['vx'], s['vy']))
    return {
        'outcome': outcome,
        'clauses': clauses,
        'landing': 1 if env.already_landing else 0,
        'crash': 1 if env.already_crash else 0,
        'timeout': 1 if env.already_timeout else 0,
        'steps': steps,
        'return': total,
        'x_end': float(s['x']),
        'v_end': v,
        'abs_x_end': abs(float(s['x'])),
        'abs_theta_end': abs(float(np.rad2deg(s['theta']))),
        'abs_vtheta_end': abs(float(np.rad2deg(s['vtheta']))),
    }


def load_net(run_dir, which, device, env, name, k_map):
    """加载 best/latest 权重并回读 ckpt 元数据（训练预算口径的来源）"""
    path = Path(run_dir) / f'{which}.pt'
    if not path.exists():
        return None, None
    ck = torch.load(path, map_location='cpu', weights_only=True)
    check_state_scale(ck, env, f'{name}/{which}')
    net = ActorCritic(input_dim=env.state_dims, output_dim=env.action_dims)
    net.load_state_dict(ck['model_G_state_dict'])
    net.to(device=device)
    net.eval()
    tc = ck.get('train_config') or {}
    ep_id = ck.get('episode_id')
    # K（每外层 episode 的环境数）决定 CSV 外层 ep → env-episode 的换算倍率。
    # 2026-11-22 及更早的 run 里没有 train_config 键（该字段是后来才入 ckpt 的），
    # 只能回退到 ablation 注册表元数据还原；两者都缺才按 K=1 处理并在报告里标注来源。
    k, k_source = env_per_outer_for(run_dir, tc.get('n_envs'), k_map)
    acct = run_accounting(run_dir, k)
    meta = {
        'ckpt': which,
        'run_dir': str(Path(run_dir)),
        'ckpt_path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        'episode_id': ep_id,
        'best_eval_return': ck.get('best_eval_return'),
        'reward_version': ck.get('reward_version'),
        'train_config_present': bool(tc),
        'n_envs': k,
        'k_source': k_source,
        'max_episode': tc.get('max_episode'),
        # 预算两个口径分开说：env-episode（数据量）与 update 次数（梯度步数）
        'env_episodes': acct['env_episodes'],
        'updates': acct['updates'],
        'outer_ep': acct['outer_ep'],
        'seed': tc.get('seed', 'n/a'),
        'rollout_mode': tc.get('rollout_mode', 'n/a'),
        'lr': tc.get('lr', 'n/a'),
        'min_lr_ratio': tc.get('min_lr_ratio', 'n/a'),
        'warmup_epochs': tc.get('warmup_epochs', 'n/a'),
        'ent_coef': tc.get('ent_coef', 'n/a'),
        'normalize_advantage': tc.get('normalize_advantage', 'n/a'),
        'train_last_window': acct['last_window'],
        'digest': weights_digest(net),
    }
    return net, meta


def weights_digest(net):
    """权重指纹：识别「同一条确定性轨迹的多次复跑」（实测 A5/B2/A5default 同权重）"""
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().to(torch.float32).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def known_env_per_outer():
    """从 ablation 注册表还原 run 目录 -> K（没进 ckpt 的那部分训练配置只能这里抓）

    K 的三个来源：臂的 `env_per_outer`、结构性臂的 `overrides['train.n_envs']`、
    对照组元组 `(path, K)`。键既可能是 run 根目录（ckpts/ablation/A5）也可能是 run
    目录（ckpts/_b2_threads1/20261123213554），env_per_outer_for 两级都查。
    未登记的臂（旧 sequential 基线）不写进表，走 K=1 回退并在报告里标源。
    """
    mapping = {}
    for exp, meta in EXPERIMENTS.items():
        k = meta.get('env_per_outer')
        if k is None:
            k = (meta.get('overrides') or {}).get('train.n_envs')
        if k is None and meta.get('key') == 'train.n_envs':
            k = meta.get('value')
        if k:
            mapping[str(ab_dir(exp))] = int(k)
    specs = list(CONTROL_DIRS)
    for meta in EXPERIMENTS.values():
        specs += list(meta.get('controls', []))
    for spec in specs:
        path, k = control_spec(spec)
        if int(k) > 1:
            mapping.setdefault(str(path), int(k))
    return mapping


def env_per_outer_for(run_dir, ckpt_n_envs, k_map):
    """K 的取值优先级：ckpt.train_config > ablation 注册表 > 假设 K=1（并标注）"""
    if ckpt_n_envs:
        return int(ckpt_n_envs), 'ckpt.train_config'
    run_dir = Path(run_dir)
    for cand in (str(run_dir), str(run_dir.parent)):
        if cand in k_map:
            return k_map[cand], 'ablation 注册表'
    return 1, '未标注，按 K=1'


def run_accounting(run_dir, k):
    """训练预算与训练窗末窗：CSV 每个外层 episode 只记 envs[0]，故须 x K 换算到 env-episode 轴"""
    data = load_rewards(run_dir)
    if data is None or len(data['ep']) == 0:
        return {'outer_ep': None, 'env_episodes': None, 'updates': None, 'last_window': None}
    outer_max = int(data['ep'].max())
    axis = to_env_episode_axis(data, k)
    end = int(axis['_env_end']) // WINDOW * WINDOW
    last = None
    if end >= WINDOW:
        table = window_table(axis, end)
        for i in range(len(table) - 1, -1, -1):
            if table[i]:
                last = {'lo': i * WINDOW, **table[i]}
                break
    return {'outer_ep': outer_max, 'env_episodes': int(axis['_env_end']),
            'updates': outer_max + 1, 'last_window': last}


# ---------------- 汇总 ----------------

def summarize(name, meta, records):
    n = len(records)
    flags = {r['state_id']: r['landing'] for r in records}
    clause_counts = {}
    for r in records:
        for c in r['clauses']:
            if c != 'landing':
                clause_counts[c] = clause_counts.get(c, 0) + 1
    buckets = {}
    for b in BUCKET_NAMES:
        sub = [r for r in records if r['bucket'] == b]
        k = sum(r['landing'] for r in sub)
        lo, hi = wilson_ci(k, len(sub))
        buckets[b] = {'n': len(sub), 'land': k / len(sub) if sub else float('nan'),
                      'ci': (lo, hi),
                      'mean_return': float(np.mean([r['return'] for r in sub])) if sub else float('nan')}
    land = [r for r in records if r['landing']]
    return {
        'name': name,
        'meta': meta,
        'flags': flags,
        'records': records,
        'n': n,
        'n_land': int(sum(flags.values())),
        'landing': sum(flags.values()) / n if n else float('nan'),
        'ci': wilson_ci(int(sum(flags.values())), n),
        'crash_rate': float(np.mean([r['crash'] for r in records])),
        'timeout_rate': float(np.mean([r['timeout'] for r in records])),
        'mean_return': float(np.mean([r['return'] for r in records])),
        'median_return': float(np.median([r['return'] for r in records])),
        'mean_steps': float(np.mean([r['steps'] for r in records])),
        'mean_steps_land': float(np.mean([r['steps'] for r in land])) if land else float('nan'),
        # 成功局的余量（离阈值越远越稳）：中位撞地速度 / 中位横向偏差
        'land_v_med': float(np.median([r['v_end'] for r in land])) if land else float('nan'),
        'land_x_med': float(np.median([r['abs_x_end'] for r in land])) if land else float('nan'),
        'clause_counts': clause_counts,
        'buckets': buckets,
    }


def evaluate_run(name, run_dir, which_list, states, max_steps, device, env, k_map, cache):
    """一个 run 的 best/latest 全部评完，返回 [summary, ...]

    cache 以权重指纹为键：同一条确定性轨迹的多次复跑（如 A5/B2/A5default）只推演一次，
    既省墙钟，更重要的是避免把同权重当几个独立样本读。
    """
    summaries = []
    for which in which_list:
        net, meta = load_net(run_dir, which, device, env, name, k_map)
        if net is None:
            print(f'[eval] 跳过 {name}/{which}: 无 {which}.pt')
            continue
        t0 = time.perf_counter()
        hit = cache.get(meta['digest'])
        if hit is not None:
            records, dup_of = hit
            dup_of = f'{dup_of}（权重逐位相同）'
        else:
            records = []
            for i, s in enumerate(states):
                rec = rollout_state(net, env, s, max_steps)
                rec.update({'state_id': i, 'x0': float(s['x']), 'bucket': bucket_of(s['x'])})
                records.append(rec)
            cache[meta['digest']] = (records, f'{name}/{which}')
            dup_of = ''
        dt = time.perf_counter() - t0
        summ = summarize(name, meta, records)
        summ['elapsed'] = dt
        summ['dup_of'] = dup_of
        summaries.append(summ)
        tw = meta['train_last_window']
        tw_str = f"{tw['landing']*100:.1f}%" if tw else 'n/a'
        print(f"[eval] {name}/{which}: landing={summ['landing']*100:5.1f}% "
              f"(95%CI {summ['ci'][0]*100:.1f}-{summ['ci'][1]*100:.1f}) "
              f"crash={summ['crash_rate']*100:4.1f}% timeout={summ['timeout_rate']*100:4.1f}% "
              f"ret={summ['mean_return']:8.1f} steps={summ['mean_steps']:5.1f} "
              f"| K={meta['n_envs']}({meta['k_source']}) 训练窗末窗={tw_str} "
              f"| {dt:.1f}s{' | 复用 ' + dup_of if dup_of else ''}")
        del net
    return summaries


# ---------------- 报告 ----------------

def fmt_pct(x, digits=1):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x*100:.{digits}f}%'


def fmt_p(p):
    return '<0.001' if p < 1e-3 else f'{p:.3f}'


def fmt_num(x, digits=1):
    """无成功局的分组（中位数未定义）印 '-' 而不是 nan"""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return '-'
    return f'{x:.{digits}f}'


def write_summary_csv(path, summaries):
    cols = ['run', 'ckpt', 'dup_of', 'n_states', 'landing', 'ci_lo', 'ci_hi', 'crash', 'timeout',
            'mean_return', 'median_return', 'mean_steps', 'mean_steps_land',
            'land_v_med', 'land_x_med', 'near', 'mid', 'far',
            'episode_id', 'best_eval_return', 'outer_ep', 'env_episodes', 'updates',
            'n_envs', 'k_source', 'rollout_mode', 'seed', 'lr', 'min_lr_ratio',
            'warmup_epochs', 'train_last_window', 'train_last_window_reward',
            'reward_version', 'digest', 'elapsed_s']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in summaries:
            m = s['meta']
            tw = m['train_last_window'] or {}
            w.writerow([
                s['name'], m['ckpt'], s.get('dup_of', ''), s['n'], f"{s['landing']:.4f}",
                f"{s['ci'][0]:.4f}", f"{s['ci'][1]:.4f}",
                f"{s['crash_rate']:.4f}", f"{s['timeout_rate']:.4f}",
                f"{s['mean_return']:.2f}", f"{s['median_return']:.2f}",
                f"{s['mean_steps']:.1f}", f"{s['mean_steps_land']:.1f}",
                f"{s['land_v_med']:.2f}", f"{s['land_x_med']:.2f}",
                f"{s['buckets']['near']['land']:.4f}", f"{s['buckets']['mid']['land']:.4f}",
                f"{s['buckets']['far']['land']:.4f}",
                m['episode_id'], m['best_eval_return'], m['outer_ep'], m['env_episodes'],
                m['updates'], m['n_envs'], m['k_source'], m['rollout_mode'], m['seed'],
                m['lr'], m['min_lr_ratio'], m['warmup_epochs'],
                f"{tw['landing']:.4f}" if tw else '', f"{tw['reward']:.2f}" if tw else '',
                m['reward_version'], m['digest'], f"{s['elapsed']:.1f}",
            ])


def write_state_csv(path, summaries):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['run', 'ckpt', 'state_id', 'x0', 'bucket', 'landing', 'outcome',
                    'steps', 'return', 'v_end', 'abs_x_end', 'abs_theta_deg', 'abs_vtheta_deg'])
        for s in summaries:
            for r in s['records']:
                w.writerow([s['name'], s['meta']['ckpt'], r['state_id'], f"{r['x0']:.3f}",
                            r['bucket'], r['landing'], r['outcome'], r['steps'],
                            f"{r['return']:.2f}", f"{r['v_end']:.2f}", f"{r['abs_x_end']:.2f}",
                            f"{r['abs_theta_end']:.2f}", f"{r['abs_vtheta_end']:.2f}"])


def render_report(args, summaries, states, out_dir, env, header):
    lines = ['# 固定状态集配对横评（eval_ckpts.py）', '']
    lines += header
    lines.append('')

    order = sorted(summaries, key=lambda s: -s['landing'])
    by_key = {(s['name'], s['meta']['ckpt']): s for s in summaries}

    # ---- 1 总览 ----
    lines += ['## 1. 总览（按 deterministic landing 降序）', '',
              '| Run/ckpt | landing% | 95% CI | crash% | timeout% | mean return | mean steps |'
              ' 训练窗末窗 landing | K | env-episode | update 次数 | episode_id |'
              ' best_eval_return | 同权重 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in order:
        m = s['meta']
        tw = m['train_last_window']
        ber = m['best_eval_return']
        cells = [
            f"{s['name']}/{m['ckpt']}",
            fmt_pct(s['landing']),
            f"{fmt_pct(s['ci'][0])}-{fmt_pct(s['ci'][1])}",
            fmt_pct(s['crash_rate']),
            fmt_pct(s['timeout_rate']),
            f"{s['mean_return']:.0f}",
            f"{s['mean_steps']:.0f}",
            fmt_pct(tw['landing']) if tw else 'n/a',
            f"{m['n_envs']} ({m['k_source']})",
            str(m['env_episodes'] or 'n/a'),
            str(m['updates'] or 'n/a'),
            str(m['episode_id']),
            f"{ber:.0f}" if isinstance(ber, (int, float)) and math.isfinite(ber) else 'n/a',
            s.get('dup_of') or '-',
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append(f'- 状态集：{len(states)} 个固定初始状态（seed={args.states_seed}），'
                 f'分桶 near(|x0|<{BUCKET_EDGES[0]:g}) / mid / far(>={BUCKET_EDGES[1]:g})，'
                 f'桶容量 ' + ', '.join(
                     f'{b}={sum(1 for s in states if bucket_of(s["x"]) == b)}'
                     for b in BUCKET_NAMES))
    both_flags = [s['flags'] for s in summaries]
    if both_flags:
        all_land = sum(1 for i in range(len(states))
                       if all(f.get(i, 0) for f in both_flags))
        none_land = sum(1 for i in range(len(states))
                        if not any(f.get(i, 0) for f in both_flags))
        lines.append(f'- 状态集覆盖度：全部被测 ckpt 都能着陆的状态 {all_land} 个、'
                     f'全部都不能着陆的状态 {none_land} 个（两者都不为 0 才说明难度谱没塌）')
    dups = [(s['name'], s['meta']['ckpt'], s.get('dup_of')) for s in summaries if s.get('dup_of')]
    if dups:
        lines.append('- 权重重复（同一条确定性轨迹的复跑，不是独立样本）：'
                     + '; '.join(f"{n}/{c} = {d}" for n, c, d in dups))
    if not all(s['meta']['train_config_present'] for s in summaries):
        lines.append('- 预算口径提醒：本项目所有满训 run 的 env-episode 预算恒为 50000（旧基线 50000x1、'
                     'A5/A6 12500x4、K2 25000x2、K8 6250x8）。“外层 episode 更小”不等于训练更少，'
                     '真正变的是梯度更新次数。K 列标了每个 run 的换算倍率及其来源。')
    lines.append('')

    # ---- 2 分桶 ----
    lines += ['## 2. 分桶 landing%（难例分层）', '',
              '| Run/ckpt | near n | near | mid n | mid | far n | far | far-near 差 (pp) |',
              '|---|---|---|---|---|---|---|---|']
    for s in order:
        b = s['buckets']
        gap = (b['far']['land'] - b['near']['land']) * 100
        lines.append(f"| {s['name']}/{s['meta']['ckpt']} | {b['near']['n']} | "
                     f"{fmt_pct(b['near']['land'])} | {b['mid']['n']} | "
                     f"{fmt_pct(b['mid']['land'])} | {b['far']['n']} | "
                     f"{fmt_pct(b['far']['land'])} | {gap:+.1f} |")
    lines.append('')

    # ---- 3 McNemar ----
    ref_key = None
    if args.ref != 'none':
        cands = [s for s in summaries if s['name'] == args.ref]
        ref_key = next((s for s in cands if s['meta']['ckpt'] == 'best'),
                       cands[0] if cands else None)
    if ref_key is None and args.ref != 'none':
        lines.append(f'> 注：面板中没有参照 run `{args.ref}`，跳过配对检验。')
    elif ref_key is not None:
        m = len(summaries) - 1
        bonf = ALPHA / m if m > 0 else ALPHA
        lines += [f'## 3. 配对 McNemar（参照 {ref_key["name"]}/{ref_key["meta"]["ckpt"]}，'
                  f'精确二项双侧；Bonferroni α/{m}={bonf:.4f}）', '',
                  '| Run/ckpt | landing% | Δ (pp) | 参照独成 | 本 run 独成 | p | 显著 |'
                  ' p(near) | p(mid) | p(far) |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for s in order:
            if s is ref_key:
                continue
            b_, c_, _both, _neither = paired_counts(s['flags'], ref_key['flags'])
            p = mcnemar_exact(b_, c_)
            delta = (s['landing'] - ref_key['landing']) * 100
            bucket_p = []
            for bk in BUCKET_NAMES:
                ids = [r['state_id'] for r in s['records'] if r['bucket'] == bk]
                fb = {i: s['flags'][i] for i in ids}
                fr = {i: ref_key['flags'][i] for i in ids}
                bb, cc, _x, _y = paired_counts(fb, fr)
                bucket_p.append(mcnemar_exact(bb, cc))
            sig = 'YES' if p <= bonf else ('nominal' if p <= ALPHA else 'no')
            lines.append(f"| {s['name']}/{s['meta']['ckpt']} | {fmt_pct(s['landing'])} | "
                         f"{delta:+.1f} | {c_} | {b_} | {fmt_p(p)} | {sig} | "
                         + ' | '.join(fmt_p(x) for x in bucket_p) + ' |')
        lines += ['', f'列义：「参照独成」= 参照着陆而本 run 失败的状态数 c，「本 run 独成」= b；'
                  f'Δ = (b - c)/N x 100。p 为 McNemar 精确双侧，桶内 p 用同桶状态子集重算。', '']

    if args.pairwise == 'all':
        lines += ['## 3b. 全矩阵配对（单元格 = 行 - 列 的 landing 差 pp）', '']
        keys = [(s['name'], s['meta']['ckpt']) for s in order]
        lines.append('| Run/ckpt | ' + ' | '.join(f'{k[0]}/{k[1]}' for k in keys) + ' |')
        lines.append('|---' * (len(keys) + 1) + '|')
        for ka in keys:
            row = [f'**{ka[0]}/{ka[1]}**']
            for kb in keys:
                if ka == kb:
                    row.append('-')
                    continue
                sa, sb = by_key[ka], by_key[kb]
                a_only, b_only, _both, _n = paired_counts(sa['flags'], sb['flags'])
                p = mcnemar_exact(a_only, b_only)
                d = (sa['landing'] - sb['landing']) * 100
                mark = f'{d:+.1f}'
                if p <= ALPHA:
                    mark += '*' if d > 0 else '^'
                row.append(mark)
            lines.append('| ' + ' | '.join(row) + ' |')
        lines += ['', '（* = 行显著优于列、^ = 行显著劣于列，α=0.05 未做多重比较修正）', '']

    # ---- 4 归因 ----
    clause_order = ['v', 'x', 'theta', 'vtheta', 'out_side', 'out_top', 'timeout', 'unspecified']
    lines += ['## 4. 失败归因（条款命中数，可重叠）', '',
              '| Run/ckpt | crash n | 含 v | 含 x(偏出靶区) | 含 theta | 含 vtheta | 飞出边界 | timeout |'
              ' 成功局中位 v | 成功局中位 \\|x\\| |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for s in order:
        cc = s['clause_counts']
        n_crash = int(round(s['crash_rate'] * s['n']))
        oob = cc.get('out_side', 0) + cc.get('out_top', 0)
        lines.append(
            f"| {s['name']}/{s['meta']['ckpt']} | {n_crash} | {cc.get('v', 0)} | "
            f"{cc.get('x', 0)} | {cc.get('theta', 0)} | {cc.get('vtheta', 0)} | {oob} | "
            f"{cc.get('timeout', 0)} | {fmt_num(s['land_v_med'])} | {fmt_num(s['land_x_med'])} |")
    lines += ['', '注：一次 crash 可同时命中多条条款（如 v 与 x 同时越线），故各列之和可大于 crash 数；'
              '「含 x」是触地时 |x| >= 靶区半径 50 m（偏出靶区），「飞出边界」是 x/y 越出仿真范围。', '']

    # ---- 5 best vs latest ----
    pairs = {}
    for s in summaries:
        pairs.setdefault(s['name'], {})[s['meta']['ckpt']] = s
    both_names = [n for n, d in pairs.items() if 'best' in d and 'latest' in d]
    if both_names:
        lines += ['## 5. best.pt vs latest.pt（winner\'s curse 检验）', '',
                  '| Run | best landing | latest landing | Δ (pp) | b(best only) | c(latest only) | p |'
                  ' best_eval_return | 选优方向与实测是否一致 |',
                  '|---|---|---|---|---|---|---|---|---|']
        for name in sorted(both_names):
            sb, sl = pairs[name]['best'], pairs[name]['latest']
            b_, c_, _both, _n = paired_counts(sb['flags'], sl['flags'])
            p = mcnemar_exact(b_, c_)
            delta = (sb['landing'] - sl['landing']) * 100
            verdict = ('best 实测更好' if delta > 0 else 'latest 实测更好') if p <= ALPHA else '无显著差异'
            ber = sb['meta']['best_eval_return']
            ber_str = (f'{ber:.0f}' if isinstance(ber, (int, float))
                       and math.isfinite(ber) else 'n/a')
            lines.append(f"| {name} | {fmt_pct(sb['landing'])} | {fmt_pct(sl['landing'])} | "
                         f"{delta:+.1f} | {b_} | {c_} | {fmt_p(p)} | {ber_str} | {verdict} |")
        lines.append('')

    # ---- 6 读数要点 ----
    lines += ['## 6. 读数要点（脚本自动生成的事实，结论解释见 doc §8）', '']
    for line in key_findings(args, summaries, ref_key):
        lines.append(f'- {line}')
    lines.append('')
    Path(out_dir, 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return lines


def key_findings(args, summaries, ref_key):
    out = []
    order = sorted(summaries, key=lambda s: -s['landing'])
    top, bottom = order[0], order[-1]
    out.append(f"deterministic 口径第一名 {top['name']}/{top['meta']['ckpt']} "
               f"{fmt_pct(top['landing'])}（95%CI {fmt_pct(top['ci'][0])}-{fmt_pct(top['ci'][1])}），"
               f"最末 {bottom['name']}/{bottom['meta']['ckpt']} {fmt_pct(bottom['landing'])}")

    # 训练窗读数与 deterministic 的落差
    gaps = [(s, (s['meta']['train_last_window']['landing'] - s['landing']))
            for s in summaries if s['meta']['train_last_window']]
    if gaps:
        worst = max(gaps, key=lambda g: g[1])
        out.append(f"训练窗末窗与 deterministic 落差最大的是 {worst[0]['name']}/"
                   f"{worst[0]['meta']['ckpt']}：{fmt_pct(worst[0]['meta']['train_last_window']['landing'])} "
                   f"vs {fmt_pct(worst[0]['landing'])}（{(worst[1])*100:+.1f}pp）"
                   f"——末窗 landing 带 multinomial 探索，不能当部署读数")
        detached = [f"{s['name']}/{s['meta']['ckpt']}"
                    f"(训练窗 {fmt_pct(s['meta']['train_last_window']['landing'])} "
                    f"vs deterministic {fmt_pct(s['landing'])})"
                    for s, g in gaps if s['landing'] < 0.6 and g > 0.2]
        if detached:
            out.append('训练窗 >80% 但 deterministic 不足 60%（读数脱节）：' + '; '.join(detached))

    # 难尾巴才是部署口径：按 far 桶重排名
    by_far = sorted(summaries, key=lambda s: -(s['buckets']['far']['land']
                                               if not math.isnan(s['buckets']['far']['land'])
                                               else -1))[:3]
    out.append('far 桶（|x0|>=' + f'{BUCKET_EDGES[1]:g}' + ' m）前三名：'
               + ', '.join(f"{s['name']}/{s['meta']['ckpt']} "
                           f"{fmt_pct(s['buckets']['far']['land'])}"
                           f"(总体 {fmt_pct(s['landing'])})" for s in by_far))

    # 远桶崩盘：总分尚可但难例不合格
    hard = [s for s in summaries if s['landing'] >= 0.5 and s['buckets']['far']['land'] < 0.2]
    if hard:
        out.append('总体 >=50% 但 far 桶 <20% 的 run（"会刷分"式高分）：'
                   + ', '.join(f"{s['name']}/{s['meta']['ckpt']}"
                               f"({fmt_pct(s['landing'])}/{fmt_pct(s['buckets']['far']['land'])})"
                               for s in hard))

    # 与参照的显著差
    if ref_key is not None:
        m = len(summaries) - 1
        bonf = ALPHA / m if m > 0 else ALPHA
        better, worse = [], []
        for s in summaries:
            if s is ref_key:
                continue
            b_, c_, _both, _n = paired_counts(s['flags'], ref_key['flags'])
            p = mcnemar_exact(b_, c_)
            if p > ALPHA:
                continue
            d = (s['landing'] - ref_key['landing']) * 100
            tag = f"{s['name']}/{s['meta']['ckpt']} {d:+.1f}pp p={fmt_p(p)}"
            (better if d > 0 else worse).append(
                tag + ('（过 Bonferroni）' if p <= bonf else '（仅 nominal）'))
        out.append(f"vs 参照 {ref_key['name']}/{ref_key['meta']['ckpt']} "
                   f"({fmt_pct(ref_key['landing'])})：显著更好 = "
                   + ('; '.join(better) if better else '无')
                   + '；显著更差 = ' + ('; '.join(worse) if worse else '无'))

    # best/latest 反选
    pairs = {}
    for s in summaries:
        pairs.setdefault(s['name'], {})[s['meta']['ckpt']] = s
    flips = []
    for name, d in pairs.items():
        if 'best' in d and 'latest' in d:
            delta = (d['best']['landing'] - d['latest']['landing']) * 100
            b_, c_, _both, _n = paired_counts(d['best']['flags'], d['latest']['flags'])
            p = mcnemar_exact(b_, c_)
            if p <= ALPHA:
                flips.append(f"{name} {delta:+.1f}pp p={fmt_p(p)}")
    if flips:
        out.append('best.pt 与 latest.pt 的 deterministic 着陆率显著背离：' + '; '.join(flips))

    # 判据相关性
    with_ret = [s for s in summaries if isinstance(s['meta']['best_eval_return'], float)
                and math.isfinite(s['meta']['best_eval_return'])]
    if len(with_ret) >= 4:
        rho_ret = spearman([s['meta']['best_eval_return'] for s in with_ret],
                           [s['landing'] for s in with_ret])
        rho_obs = spearman([s['mean_return'] for s in summaries],
                           [s['landing'] for s in summaries])
        out.append(f"best_eval_return 与 deterministic landing 的秩相关 rho={rho_ret:.2f}；"
                   f"本次实测 mean return 与 landing 的秩相关 rho={rho_obs:.2f}"
                   f"（rho 越低说明 return 类判据越不能反映真实着陆能力）")
    return out


# ---------------- 主流程 ----------------

def load_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', default=str(ROOT / 'cfg' / 'default.yaml'),
                    help='读 train.max_steps（与训练/推理同口径）')
    ap.add_argument('--panel', default='default', choices=['default', 'none'],
                    help='面板：default=满训 run 全集；配 --exp/--runs 增补或覆盖')
    ap.add_argument('--exp', nargs='*', default=[], help='从 ablation 注册表解析臂+对照的 run')
    ap.add_argument('--runs', default=None, help='name=path,name=path（path 为 run 根目录或 run 目录）')
    ap.add_argument('--ckpt', default='best', choices=['best', 'latest', 'both'])
    ap.add_argument('--ref', default='K2',
                    help='McNemar 参照 run 名（默认当前采纳基线 K2；none 关闭配对表）')
    ap.add_argument('--pairwise', default='ref', choices=['ref', 'all'])
    ap.add_argument('--states', type=int, default=DEFAULT_N_STATES)
    ap.add_argument('--states-seed', type=int, default=DEFAULT_STATES_SEED)
    ap.add_argument('--states-file', default=None, help='复用已固化的状态集 csv（跨轮次可比）')
    ap.add_argument('--limit', type=int, default=None, help='调试：只跑前 N 个状态')
    ap.add_argument('--out', default=None, help='产物目录，默认 ckpts/eval/<时间戳>')
    ap.add_argument('--device', default='cpu',
                    help='评测设备，默认 cpu（跨轮次可比）；auto=cuda>mps>cpu')
    ap.add_argument('--threads', type=int, default=1,
                    help='CPU 计算线程数（仅 cpu 生效），默认 1 与 B2 口径一致；0=沿用 torch 默认')
    ap.add_argument('--dry-run', action='store_true', help='只盘点面板与预算，不跑 rollout')
    return ap.parse_args()


def ref_of(args, summaries):
    """按名字取参照 summary（同名 best/latest 都在时优先 best），与 render_report 同口径"""
    if args.ref == 'none':
        return None
    cands = [s for s in summaries if s['name'] == args.ref]
    return next((s for s in cands if s['meta']['ckpt'] == 'best'),
                cands[0] if cands else None)


def main(args=None):
    args = args if isinstance(args, argparse.Namespace) else load_args()
    # 本机控制台 stdout 为 gbk/strict：报告里出现不可编码字符时宁可替成 '?'，
    # 也不能像 U+2713 那样在 print 中途抛 UnicodeEncodeError 把输出截断。
    try:
        sys.stdout.reconfigure(errors='replace')
    except Exception:
        pass
    with open(args.cfg, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    max_steps = cfg['train']['max_steps']

    panel = resolve_panel(args)
    if not panel:
        sys.exit('[error] 面板解析后为空（各 run 目录下均无 rewards.csv）')
    device = resolve_device(args.device)
    if args.threads and args.threads > 0 and device.type == 'cpu':
        torch.set_num_threads(args.threads)
    env = Rocket(max_steps=max_steps)
    which_list = ['best', 'latest'] if args.ckpt == 'both' else [args.ckpt]
    k_map = known_env_per_outer()

    print(f'[eval] 面板 {len(panel)} 个 run x {which_list} x '
          f'{args.states if not args.limit else args.limit} 个固定状态 | '
          f'device={device} threads={args.threads} max_steps={max_steps}')
    if args.dry_run:
        seen_digests = {}
        for name, _root, run_dir in panel:
            for which in which_list:
                _net, meta = load_net(run_dir, which, device, env, name, k_map)
                if meta is None:
                    print(f'  {name}/{which}: 无 checkpoint')
                    continue
                tw = meta['train_last_window']
                dup = seen_digests.get(meta['digest'])
                if dup is None:
                    seen_digests[meta['digest']] = f'{name}/{which}'
                print(f"  {name}/{which}: ep={meta['episode_id']} "
                      f"outer_ep={meta['outer_ep']} env-ep={meta['env_episodes']} "
                      f"updates={meta['updates']} K={meta['n_envs']}({meta['k_source']}) "
                      f"mode={meta['rollout_mode']} seed={meta['seed']} lr={meta['lr']} "
                      f"best_eval_return={meta['best_eval_return']} "
                      f"reward_version={meta['reward_version']} "
                      f"train_last_window={fmt_pct(tw['landing']) if tw else 'n/a'} "
                      f"digest={meta['digest']}"
                      + (f' 同权重于 {dup}' if dup else ''))
        return None

    states = build_state_set(env, args.states, args.states_seed, args.states_file)
    if args.limit:
        states = states[:args.limit]

    ts = datetime.now().strftime('%Y%m%d%H%M%S')
    out_dir = Path(args.out) if args.out else ROOT / 'ckpts' / 'eval' / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    summaries = []
    cache = {}
    for name, _root, run_dir in panel:
        if not any((Path(run_dir) / f'{w}.pt').exists() for w in which_list):
            print(f'[eval] 跳过 {name}: {run_dir} 下无 {"/".join(which_list)}')
            continue
        summaries += evaluate_run(name, run_dir, which_list, states, max_steps, device,
                                 env, k_map, cache)
    if not summaries:
        sys.exit('[error] 没有任何 run 评测成功')

    write_summary_csv(out_dir / 'summary.csv', summaries)
    write_state_csv(out_dir / 'per_state.csv', summaries)
    save_states(out_dir / 'states.csv', states)

    versions = sorted({s['meta']['reward_version'] for s in summaries},
                      key=lambda x: (x is None, x))
    mismatch = any(v is not None and v != REWARD_VERSION for v in versions)
    header = [
        f'- 生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}（总耗时 '
        f'{(time.perf_counter()-t_all)/60:.1f} min）',
        f'- 命令：`{" ".join(sys.argv)}`',
        f'- 解释器：{sys.version.split()[0]} @ {sys.executable} | torch {torch.__version__} '
        f'| numpy {np.__version__}',
        f'- 评测口径：device={device} threads={args.threads} max_steps={max_steps} '
        f'deterministic argmax（与 inference.py 同一动作路径）；所有 ckpt 都在当前 rocket.py '
        f'的动力学与奖励下重推，所以 mean return 列也是同口径可比的',
        f'- 环境动力学：当前 REWARD_VERSION={REWARD_VERSION}，ckpt 内标注 {versions}'
        f'（None=该 run 早于 reward_version 入 ckpt，不视为不一致）'
        + ('；!! 存在显式不一致的 ckpt，landing 口径需人工复核' if mismatch else ''),
        f'- run 目录：' + '; '.join(f'{n}={Path(d).relative_to(ROOT)}' for n, _r, d in panel
                                    if any(s['name'] == n for s in summaries)),
    ]
    lines = render_report(args, summaries, states, out_dir, env, header)
    print('\n'.join(lines[:12]))
    print(f'\n[eval] 报告: {out_dir / "report.md"}')
    print(f'[eval] 明细: {out_dir / "per_state.csv"} / summary.csv / states.csv')
    # 返回而不是退出码：ablation.py eval 需要拿 summary 回写实验档案
    return {'summaries': summaries, 'out_dir': out_dir, 'ref': ref_of(args, summaries)}


if __name__ == '__main__':
    main()
