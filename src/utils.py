"""跨模块共用的小工具：设备解析（train.py 与 inference.py 保持同一优先级）、检查点兼容性校验"""
import numpy as np
import torch


def resolve_device(name='auto'):
    """将设备名解析为 torch.device。

    name='auto' 按 cuda > mps > cpu 自动选择（与 torch.load 的 map_location 无关，
    检查点统一先加载到 cpu 再 .to(device)，因此续训/推理跨设备加载始终安全）。
    显式指定 cuda/mps 但本机不可用时直接报错，避免训练/评估悄悄回退到 cpu。
    """
    name = (name or 'auto').lower()
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError(f"指定了设备 {name}，但本机 CUDA 不可用")
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError(f"指定了设备 {name}，但本机 MPS 不可用")
    return torch.device(name)


def check_state_scale(ckpt_dict, env, source=''):
    """校验检查点内的 state_scale 与环境当前归一化尺度是否一致。

    build_ckpt 随权重一并保存 state_scale，此处兑现其「兼容性校验」承诺：
    不一致说明归一化已变（如坐标范围、max_steps 改动），继续加载会让网络
    输入分布错位、结果静默失真，故直接抛错终止；旧检查点无该键时仅提示跳过。
    训练续训（train.py resume）与推理加载（inference.py）共用本函数。
    """
    saved = ckpt_dict.get('state_scale')
    if saved is None:
        print(f"  [提示] {source or '检查点'} 无 state_scale 键，跳过归一化兼容性校验")
        return
    env_scale = np.asarray(env.state_scale, dtype=np.float64)
    ckpt_scale = np.asarray(saved, dtype=np.float64)
    if not np.allclose(ckpt_scale, env_scale):
        raise RuntimeError(
            f"{source or '检查点'} 的 state_scale 与当前环境不一致：\n"
            f"  ckpt: {ckpt_scale}\n  env : {env_scale}\n"
            "归一化已变更，旧检查点不再适用"
            "（续训请从头重新训练，推理请换用与当前配置匹配的检查点目录）")
    print(f"  [校验] state_scale 与当前环境一致（{source or '检查点'}）")
