#!/usr/bin/env python
"""
多GPU并行教师模型语料生成脚本
"""

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Process, Queue

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import load_config, load_jsonl, save_jsonl


def worker_process(
    worker_id: int,
    gpu_ids: str,
    data_chunk: list,
    start_idx: int,
    config: dict,
    output_dir: str,
    num_samples: int,
    save_interval: int,
):
    """
    Worker进程：在指定GPU上运行教师模型生成

    Args:
        worker_id: Worker ID
        gpu_ids: 分配给该worker的GPU IDs (如 "0,1")
        data_chunk: 该worker负责的数据分片
        start_idx: 该分片在原始数据中的起始索引
        config: 配置字典
        output_dir: 输出目录
        num_samples: 每个问题采样数量
        save_interval: 保存间隔
    """
    # 设置该worker使用的GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
    print(f"[Worker {worker_id}] Using GPUs: {gpu_ids}")

    # 延迟导入，确保CUDA_VISIBLE_DEVICES生效
    from core import TeacherModel

    teacher_config = config.get("teacher", {})

    # 初始化教师模型
    teacher = TeacherModel(
        model_name_or_path=teacher_config.get("model_name_or_path"),
        torch_dtype=teacher_config.get("torch_dtype", "bfloat16"),
        device_map=teacher_config.get("device_map", "auto"),
        max_new_tokens=teacher_config.get("max_new_tokens", 2048),
        temperature=teacher_config.get("temperature", 1.0),
        top_p=teacher_config.get("top_p", 0.95),
        do_sample=teacher_config.get("do_sample", True),
        num_samples=num_samples,
        use_vllm=teacher_config.get("use_vllm", True),
        tensor_parallel_size=teacher_config.get("tensor_parallel_size", 1),
        gpu_memory_utilization=teacher_config.get("gpu_memory_utilization", 0.9),
        use_chat_template=teacher_config.get("use_chat_template", True),
        truncate_after_boxed=teacher_config.get("truncate_after_boxed", True),
    )

    # 加载模型
    teacher.load()

    # 生成结果
    results = []
    output_file = os.path.join(output_dir, f"worker_{worker_id}_results.jsonl")

    print(f"[Worker {worker_id}] Processing {len(data_chunk)} problems...")

    start_time = time.time()

    for i, item in enumerate(data_chunk):
        problem_idx = start_idx + i
        problem = item.get("problem", "")

        try:
            responses = teacher.generate(problem, num_samples=num_samples)
        except Exception as e:
            print(f"[Worker {worker_id}] Error at problem {problem_idx}: {e}")
            responses = [""] * num_samples

        # 每条回答作为单独一条记录
        for sample_idx, response in enumerate(responses):
            result = {
                "problem": problem,
                "response": response,
                "ground_truth_answer": item.get("answer", item.get("ground_truth_answer", "")),
                "ground_truth_solution": item.get("solution", item.get("ground_truth_solution", "")),
                "subject": item.get("subject", ""),
                "level": item.get("level", ""),
                "unique_id": item.get("unique_id", ""),
                "problem_idx": problem_idx,
                "sample_idx": sample_idx,
                "sample_id": f"{problem_idx}_{sample_idx}",
            }
            results.append(result)

        # 定期保存checkpoint
        if (i + 1) % save_interval == 0:
            with open(output_file, 'w', encoding='utf-8') as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1)
            remaining = avg_time * (len(data_chunk) - i - 1)
            print(f"[Worker {worker_id}] Checkpoint saved: {i+1}/{len(data_chunk)}, ETA: {remaining/60:.1f} min")

    # 最终保存
    with open(output_file, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f"[Worker {worker_id}] Completed. Saved {len(results)} samples to {output_file}")

    # 卸载模型
    teacher.unload()


def main():
    parser = argparse.ArgumentParser(description="Parallel Teacher Model Generation Script")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to config file")
    parser.add_argument("--input_file", type=str, default=None,
                        help="Input file (MATH-500 jsonl)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory from config")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Override model path from config")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of problems to process")
    parser.add_argument("--gpus", type=str, default="0,1,2,3",
                        help="GPU IDs to use (e.g., '0,1,2,3')")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    teacher_config = config.get("teacher", {})
    data_config = config.get("data", {})

    # 使用命令行参数覆盖配置
    input_file = args.input_file or data_config.get("dataset_path")
    output_dir = args.output_dir or teacher_config.get("output_dir", "./outputs/teacher_generated")
    model_path = args.model_path or teacher_config.get("model_name_or_path")
    max_samples = args.max_samples or data_config.get("max_samples")

    # 更新配置中的模型路径
    if model_path:
        config["teacher"]["model_name_or_path"] = model_path

    # 解析GPU配置
    gpus = [int(g) for g in args.gpus.split(',')]
    tensor_parallel_size = teacher_config.get("tensor_parallel_size", 2)
    num_workers = len(gpus) // tensor_parallel_size

    if num_workers < 1:
        print(f"Error: Not enough GPUs. Need at least {tensor_parallel_size} GPUs for tensor_parallel_size={tensor_parallel_size}")
        sys.exit(1)

    print("=" * 60)
    print("Teacher Generation - Parallel Mode")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_dir}")
    print(f"GPUs: {gpus}")
    print(f"Tensor parallel size: {tensor_parallel_size}")
    print(f"Number of workers: {num_workers}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    raw_data = load_jsonl(input_file)

    if max_samples:
        raw_data = raw_data[:max_samples]

    print(f"Total problems to process: {len(raw_data)}")

    # 获取配置参数
    num_samples = teacher_config.get("num_samples", 8)
    save_interval = teacher_config.get("save_interval", 10)

    # 分配数据给各个worker
    chunk_size = math.ceil(len(raw_data) / num_workers)
    workers = []

    for i in range(num_workers):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(raw_data))
        data_chunk = raw_data[start_idx:end_idx]

        if not data_chunk:
            continue

        # 分配GPU给该worker
        worker_gpu_start = i * tensor_parallel_size
        worker_gpus = gpus[worker_gpu_start:worker_gpu_start + tensor_parallel_size]
        gpu_ids = ','.join(str(g) for g in worker_gpus)

        print(f"Worker {i}: problems {start_idx}-{end_idx-1}, GPUs: {gpu_ids}")

        p = Process(
            target=worker_process,
            args=(
                i,
                gpu_ids,
                data_chunk,
                start_idx,
                config,
                output_dir,
                num_samples,
                save_interval,
            )
        )
        workers.append(p)

    # 顺序启动workers（避免vLLM初始化冲突）
    print("\nStarting workers...")
    for i, p in enumerate(workers):
        p.start()
        if i < len(workers) - 1:
            print(f"Waiting 30s before starting next worker...")
            time.sleep(30)

    # 等待所有workers完成
    for p in workers:
        p.join()

    print("\n" + "=" * 60)
    print("All workers completed. Merging results...")
    print("=" * 60)

    # 合并所有worker的结果
    all_results = []
    for i in range(num_workers):
        worker_file = os.path.join(output_dir, f"worker_{i}_results.jsonl")
        if os.path.exists(worker_file):
            with open(worker_file, 'r', encoding='utf-8') as f:
                for line in f:
                    all_results.append(json.loads(line.strip()))

    # 按problem_idx和sample_idx排序
    all_results.sort(key=lambda x: (x.get("problem_idx", 0), x.get("sample_idx", 0)))

    # 保存合并后的结果
    output_file = os.path.join(output_dir, "teacher_responses.jsonl")
    save_jsonl(all_results, output_file)

    print(f"\nMerged {len(all_results)} samples to {output_file}")
    print("=" * 60)
    print("Teacher generation completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
