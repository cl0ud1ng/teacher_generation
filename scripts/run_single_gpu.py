#!/usr/bin/env python
"""
单GPU教师模型语料生成脚本
"""

import argparse
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Teacher Model Generation Script")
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
    parser.add_argument("--gpus", type=str, default=None,
                        help="GPU IDs to use (e.g., '0,1')")
    args = parser.parse_args()

    # 设置 GPU（必须在导入 torch 之前）
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        print(f"Setting CUDA_VISIBLE_DEVICES={args.gpus}")

    # 延迟导入
    from core import TeacherModel, load_config, load_jsonl, save_jsonl

    # 加载配置
    config = load_config(args.config)
    teacher_config = config.get("teacher", {})
    data_config = config.get("data", {})

    # 使用命令行参数覆盖配置
    input_file = args.input_file or data_config.get("dataset_path")
    output_dir = args.output_dir or teacher_config.get("output_dir", "./outputs/teacher_generated")
    model_path = args.model_path or teacher_config.get("model_name_or_path")
    max_samples = args.max_samples or data_config.get("max_samples")

    print("=" * 60)
    print("Teacher Generation - Single GPU Mode")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_dir}")
    print(f"Max samples: {max_samples}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载输入数据
    raw_data = load_jsonl(input_file)

    if max_samples:
        raw_data = raw_data[:max_samples]

    # 转换数据格式（兼容原始 MATH-500 格式）
    data = []
    for item in raw_data:
        data.append({
            "problem": item.get("problem", ""),
            "ground_truth_answer": item.get("answer", item.get("ground_truth_answer", "")),
            "ground_truth_solution": item.get("solution", item.get("ground_truth_solution", "")),
            "subject": item.get("subject", ""),
            "level": item.get("level", ""),
            "unique_id": item.get("unique_id", ""),
        })

    print(f"\nProcessing {len(data)} problems...")

    # 初始化教师模型
    num_samples = teacher_config.get("num_samples", 8)
    teacher = TeacherModel(
        model_name_or_path=model_path,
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
        inference_batch_size=teacher_config.get("inference_batch_size"),
    )

    print(f"Generating {num_samples} responses per problem...")

    # 加载模型
    teacher.load()

    # 批量生成
    save_interval = teacher_config.get("save_interval", 10)
    results = teacher.generate_batch(
        data,
        prompt_key="problem",
        output_dir=output_dir,
        save_interval=save_interval,
        num_samples=num_samples,
    )

    # 保存最终结果
    output_file = os.path.join(output_dir, "teacher_responses.jsonl")
    save_jsonl(results, output_file)

    # 卸载模型
    teacher.unload()

    print("\n" + "=" * 60)
    print("Teacher generation completed!")
    print(f"Output saved to: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
