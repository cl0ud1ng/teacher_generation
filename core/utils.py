"""
工具函数模块
"""

import json
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml


def load_config(config_path: str) -> Dict:
    """
    加载 YAML 配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def save_config(config: Dict, output_path: str):
    """
    保存配置到 YAML 文件

    Args:
        config: 配置字典
        output_path: 输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def set_seed(seed: int):
    """
    设置随机种子

    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")


def load_jsonl(input_path: str) -> List[Dict]:
    """
    从 JSONL 文件加载数据

    Args:
        input_path: 输入路径

    Returns:
        数据列表
    """
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    print(f"Loaded {len(data)} samples from {input_path}")
    return data


def save_jsonl(data: List[Dict], output_path: str):
    """
    保存数据到 JSONL 文件

    Args:
        data: 数据列表
        output_path: 输出路径
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"Saved {len(data)} samples to {output_path}")


def get_device(device_id: Optional[int] = None) -> torch.device:
    """
    获取设备

    Args:
        device_id: GPU ID，None 表示自动选择

    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        if device_id is not None:
            device = torch.device(f"cuda:{device_id}")
        else:
            device = torch.device("cuda")
        print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    return device


def print_gpu_memory():
    """打印 GPU 内存使用情况"""
    if not torch.cuda.is_available():
        print("No GPU available")
        return

    device_count = torch.cuda.device_count()
    print(f"\nGPU Memory Usage ({device_count} device(s)):")

    for i in range(device_count):
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        allocated = torch.cuda.memory_allocated(i) / 1e9
        free = total - allocated

        print(f"  GPU {i} ({torch.cuda.get_device_name(i)}):")
        print(f"    Total: {total:.2f} GB")
        print(f"    Allocated: {allocated:.2f} GB")
        print(f"    Free: {free:.2f} GB")
