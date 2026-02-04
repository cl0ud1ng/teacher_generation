"""
Core module for teacher generation
"""

from .teacher_model import TeacherModel, SYSTEM_PROMPT, FEW_SHOT_EXAMPLES
from .utils import load_config, set_seed, load_jsonl, save_jsonl, get_device, print_gpu_memory

__all__ = [
    "TeacherModel",
    "SYSTEM_PROMPT",
    "FEW_SHOT_EXAMPLES",
    "load_config",
    "set_seed",
    "load_jsonl",
    "save_jsonl",
    "get_device",
    "print_gpu_memory",
]
