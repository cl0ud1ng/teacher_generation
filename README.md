# Teacher Generation

教师模型语料生成工具，用于为知识蒸馏生成训练数据。支持 vLLM 加速和多实例并行。

## 功能特性

- 基于 vLLM 的高效批量推理
- 多实例并行处理（充分利用多卡服务器）
- 断点续传（意外中断后可继续）
- 可配置的批量大小和保存间隔

## 目录结构

```
teacher_generation/
├── configs/
│   └── config.yaml          # 配置文件
├── core/
│   ├── __init__.py
│   ├── teacher_model.py     # 教师模型核心类
│   └── utils.py             # 工具函数
├── scripts/
│   ├── run_single_gpu.py    # 单实例运行脚本
│   └── run_parallel.py      # 多实例并行脚本
└── README.md
```

## 环境要求

- Python 3.8+
- PyTorch
- vLLM
- transformers

```bash
conda activate distill
```

## 配置说明

编辑 `configs/config.yaml`：

```yaml
# 数据配置
data:
  dataset_path: "path/to/input.jsonl"  # 输入数据路径
  max_samples: null                     # 处理数量限制，null 表示全部

# 教师模型配置
teacher:
  model_name_or_path: "/path/to/model"  # 模型路径
  torch_dtype: "bfloat16"
  max_new_tokens: 4096                  # 最大生成长度
  temperature: 0.7
  top_p: 0.95
  do_sample: true
  num_samples: 10                       # 每个问题采样的回答数量
  output_dir: "./outputs/teacher_generated"
  save_interval: 10                     # 每处理 N 个问题保存一次

  # vLLM 配置
  use_vllm: true
  tensor_parallel_size: 2               # 每个实例使用的 GPU 数量
  gpu_memory_utilization: 0.8

  # 批量推理配置
  inference_batch_size: null            # null=全量提交，或设置具体数值如 32、64

  use_chat_template: true               # Instruct 模型必须为 true
  truncate_after_boxed: false           # 是否在 \boxed{} 后截断
```

## 使用方法

### 单实例模式

适用于单卡或少量 GPU：

```bash
cd teacher_generation

# 使用默认配置
python scripts/run_single_gpu.py

# 指定 GPU
python scripts/run_single_gpu.py --gpus 0,1

# 覆盖配置参数
python scripts/run_single_gpu.py \
    --input_file /path/to/input.jsonl \
    --output_dir ./outputs/my_output \
    --max_samples 100
```

### 多实例并行模式

适用于多卡服务器，充分利用所有 GPU：

```bash
cd teacher_generation

# 8 卡服务器，每实例 2 卡，共 4 个实例并行
python scripts/run_parallel.py --gpus 0,1,2,3,4,5,6,7

# 指定使用的 GPU
python scripts/run_parallel.py --gpus 0,1,2,3

# 覆盖配置参数
python scripts/run_parallel.py \
    --gpus 0,1,2,3,4,5,6,7 \
    --input_file /path/to/input.jsonl \
    --output_dir ./outputs/my_output
```

## 输入格式

JSONL 文件，每行一个 JSON 对象：

```json
{"problem": "问题内容", "answer": "标准答案", "solution": "解题过程", "subject": "学科", "level": "难度"}
```

## 输出格式

### 单实例模式

```
output_dir/
├── checkpoint.jsonl          # 断点续传文件
└── teacher_responses.jsonl   # 最终输出
```

### 多实例并行模式

```
output_dir/
├── worker_0/
│   └── checkpoint.jsonl      # Worker 0 断点文件
├── worker_1/
│   └── checkpoint.jsonl
├── ...
├── worker_0_results.jsonl    # Worker 0 结果
├── worker_1_results.jsonl
├── ...
└── teacher_responses.jsonl   # 合并后的最终输出
```

输出 JSONL 每行格式：

```json
{
  "problem": "问题内容",
  "response": "模型生成的回答",
  "ground_truth_answer": "标准答案",
  "ground_truth_solution": "标准解题过程",
  "subject": "学科",
  "level": "难度",
  "problem_idx": 0,
  "sample_idx": 0,
  "sample_id": "0_0"
}
```

## 断点续传

程序会定期保存 checkpoint，如果意外中断：

- 单实例模式：直接重新运行，会自动从断点继续
- 多实例模式：重新运行，每个 worker 会从各自的断点继续

## 性能优化建议

1. **inference_batch_size**：设为 `null` 可最大化吞吐量；如果显存不足，可设置具体数值（如 32、64）
2. **gpu_memory_utilization**：默认 0.8，可根据显存情况调整（0.85-0.95）
3. **tensor_parallel_size**：根据模型大小和 GPU 显存设置，14B 模型建议 2 卡
