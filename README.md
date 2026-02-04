# Teacher Generation

使用大语言模型（教师模型）从数学问题数据集生成训练语料的工具。

## 项目简介

本项目旨在利用强大的教师模型（如 Qwen2.5-14B-Instruct）对数学问题进行多次采样推理，生成包含详细推理步骤的训练语料。生成的语料可用于训练或微调较小的学生模型，实现知识蒸馏。

### 主要特性

- **Chain-of-Thought 推理**: 使用 few-shot 示例引导模型进行逐步推理，输出结构化的解题步骤
- **多采样生成**: 每个问题可生成多条不同的解答，增加数据多样性
- **vLLM 加速**: 支持 vLLM 推理加速，显著提升生成效率
- **多 GPU 并行**: 支持多 GPU 并行处理，充分利用计算资源
- **断点续传**: 自动保存 checkpoint，支持中断后恢复

## 项目结构

```
teacher_generation/
├── configs/
│   └── config.yaml              # 配置文件
├── core/
│   ├── __init__.py              # 模块导出
│   ├── teacher_model.py         # 教师模型核心类
│   └── utils.py                 # 工具函数
├── data/
│   └── filtered_problems.jsonl  # MATH-500 子集数据
├── scripts/
│   ├── run_parallel.py          # 多 GPU 并行运行脚本
│   └── run_single_gpu.py        # 单 GPU 运行脚本
└── README.md
```

## 数据格式

### 输入数据

输入数据为 JSONL 格式，每行一个 JSON 对象，包含以下字段：

```json
{
  "problem": "数学问题文本",
  "solution": "标准解答过程",
  "answer": "标准答案",
  "subject": "学科分类（如 Algebra, Geometry）",
  "level": "难度级别（1-5）",
  "unique_id": "唯一标识符"
}
```

`data/filtered_problems.jsonl` 是 MATH-500 数据集的一个子集，包含 42 道不同难度和学科的数学问题。

### 输出数据

输出数据同样为 JSONL 格式，每条采样结果作为单独一行：

```json
{
  "problem": "原始问题",
  "response": "模型生成的解答（包含推理步骤）",
  "ground_truth_answer": "标准答案",
  "ground_truth_solution": "标准解答",
  "subject": "学科分类",
  "level": "难度级别",
  "unique_id": "唯一标识符",
  "problem_idx": 0,
  "sample_idx": 0,
  "sample_id": "0_0"
}
```

## 安装依赖

```bash
pip install torch transformers pyyaml numpy tqdm

# 可选：安装 vLLM 以获得更快的推理速度
pip install vllm
```

## 配置说明

编辑 `configs/config.yaml` 进行配置：

```yaml
# 数据配置
data:
  dataset_path: "./data/filtered_problems.jsonl"
  max_samples: null  # null 表示使用全部数据

# 教师模型配置
teacher:
  model_name_or_path: "/path/to/your/model"  # 模型路径
  torch_dtype: "bfloat16"                     # 数据类型
  max_new_tokens: 4096                        # 最大生成长度
  temperature: 0.7                            # 采样温度
  top_p: 0.95                                 # Top-p 采样
  do_sample: true                             # 是否采样
  num_samples: 10                             # 每个问题采样次数
  output_dir: "./outputs/teacher_generated"   # 输出目录

  # vLLM 配置
  use_vllm: true                              # 是否使用 vLLM
  tensor_parallel_size: 2                     # 张量并行 GPU 数
  gpu_memory_utilization: 0.8                 # GPU 显存利用率

  # 其他配置
  use_chat_template: true                     # 使用 chat template
  truncate_after_boxed: false                 # 是否在 \boxed{} 后截断
```

## 使用方法

### 单 GPU 模式

```bash
python scripts/run_single_gpu.py \
    --config configs/config.yaml \
    --gpus 0,1
```

### 多 GPU 并行模式

```bash
python scripts/run_parallel.py \
    --config configs/config.yaml \
    --gpus 0,1,2,3
```

### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--config` | 配置文件路径 | `configs/config.yaml` |
| `--input_file` | 输入数据文件 | 配置文件中的值 |
| `--output_dir` | 输出目录 | 配置文件中的值 |
| `--model_path` | 模型路径 | 配置文件中的值 |
| `--max_samples` | 最大处理问题数 | 全部 |
| `--gpus` | 使用的 GPU ID | `0,1,2,3` |

## 生成示例

模型生成的解答采用结构化的 `<step>` 标签格式：

```
<step>
**理解问题**
我需要计算 $2^3 + 3^2$，即计算两个幂次并相加。
</step>

<step>
**计算 $2^3$**
$2^3 = 2 \times 2 \times 2 = 8$
</step>

<step>
**计算 $3^2$**
$3^2 = 3 \times 3 = 9$
</step>

<step>
**求和**
$8 + 9 = 17$
</step>

因此，答案是 $\boxed{17}$。
```

## 技术细节

### 推理后端

- **vLLM**: 推荐使用，支持高效的批量推理和张量并行
- **Transformers**: 备选方案，兼容性更好

### 多 GPU 并行策略

- 使用 `tensor_parallel_size` 控制单个模型实例使用的 GPU 数量
- 多 worker 进程并行处理不同的数据分片
- 自动合并各 worker 的输出结果

### 断点续传

- 定期保存 checkpoint 到输出目录
- 重新运行时自动从上次中断处继续

## License

MIT License
