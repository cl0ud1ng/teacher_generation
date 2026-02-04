"""
教师模型模块：负责生成训练语料（支持 CoT 推理和多条采样）
支持 vLLM 加速和原生 transformers
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm


def truncate_after_boxed(response: str) -> str:
    """
    截断响应，在第一个完整的 \\boxed{...} 后立即停止。
    防止模型重复输出答案。
    """
    # 手动匹配 \boxed{...}，支持嵌套括号
    start = response.find('\\boxed{')
    if start == -1:
        return response

    # 从 \boxed{ 开始，找到匹配的 }
    brace_count = 0
    pos = start + len('\\boxed{')
    found_end = False

    while pos < len(response):
        if response[pos] == '{':
            brace_count += 1
        elif response[pos] == '}':
            if brace_count == 0:
                # 找到匹配的结束括号
                found_end = True
                break
            else:
                brace_count -= 1
        pos += 1

    if found_end:
        # 在 boxed 结束后截断，保留一个句号或换行
        end_pos = pos + 1
        # 查找紧随其后的句号或换行作为自然结束
        remaining = response[end_pos:end_pos + 50]
        period_match = re.search(r'^[.\s]*[.。]', remaining)
        if period_match:
            end_pos += period_match.end()
        return response[:end_pos].strip()

    return response

# 检查 vLLM 是否可用
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False

from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


# System prompt for math problem solving
SYSTEM_PROMPT = """You are an expert mathematician with strong problem-solving skills.

When solving math problems, follow these guidelines:

**Reasoning Process:**
1. Understand the problem: Identify what is given and what is asked.
2. Plan your approach: Think about which mathematical concepts apply.
3. Execute step by step: Show each step of your calculation clearly.
4. State your final answer: Put your final answer in \\boxed{}.

**Output Format Requirements (IMPORTANT):**
- Wrap each reasoning step with <step> and </step> tags.
- Each <step> should contain ONE logical reasoning step.
- Do NOT use blank lines inside a <step> block.
- Separate <step> blocks with a single blank line.
- End with the final answer in \\boxed{} format.

Always think carefully and show complete reasoning."""

# Few-shot examples for chain-of-thought reasoning (using <step> tags)
FEW_SHOT_EXAMPLES = [
    {
        "problem": "What is the value of $2^3 + 3^2$?",
        "solution": """<step>
**Understand the problem**
I need to calculate $2^3 + 3^2$, which means computing two powers and adding them.
</step>

<step>
**Calculate $2^3$**
$2^3 = 2 \\times 2 \\times 2 = 8$
</step>

<step>
**Calculate $3^2$**
$3^2 = 3 \\times 3 = 9$
</step>

<step>
**Add the results**
$8 + 9 = 17$
</step>

Therefore, the answer is $\\boxed{17}$."""
    },
    {
        "problem": "Find the area of a triangle with base 6 units and height 4 units.",
        "solution": """<step>
**Understand the problem**
I need to find the area of a triangle given base = 6 units and height = 4 units.
</step>

<step>
**Recall the formula**
The area of a triangle is given by: Area = $\\frac{1}{2} \\times \\text{base} \\times \\text{height}$
</step>

<step>
**Substitute the values**
Area = $\\frac{1}{2} \\times 6 \\times 4$
</step>

<step>
**Calculate**
Area = $\\frac{1}{2} \\times 24 = 12$
</step>

Therefore, the area is $\\boxed{12}$ square units."""
    },
]


class TeacherModel:
    """教师模型：用于生成训练语料（支持 vLLM 加速）"""

    def __init__(
        self,
        model_name_or_path: str,
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.95,
        do_sample: bool = True,
        num_samples: int = 1,
        use_vllm: bool = True,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        use_chat_template: bool = True,
        truncate_after_boxed: bool = True,
        inference_batch_size: Optional[int] = None,
    ):
        """
        初始化教师模型

        Args:
            model_name_or_path: 模型名称或路径
            torch_dtype: 数据类型
            device_map: 设备映射
            max_new_tokens: 最大生成长度
            temperature: 采样温度
            top_p: Top-p 采样参数
            do_sample: 是否采样
            num_samples: 每个问题采样的回答数量
            use_vllm: 是否使用 vLLM 加速
            tensor_parallel_size: vLLM 张量并行大小（GPU 数量）
            gpu_memory_utilization: vLLM GPU 内存利用率
        """
        self.model_name_or_path = model_name_or_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        self.num_samples = num_samples
        self.use_chat_template = use_chat_template
        self.truncate_after_boxed_enabled = truncate_after_boxed
        self.inference_batch_size = inference_batch_size  # None 表示全量提交

        # 解析数据类型
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        self.torch_dtype = dtype_map.get(torch_dtype, torch.bfloat16)

        self.model = None
        self.tokenizer = None
        self.device_map = device_map

        # vLLM 配置
        self.use_vllm = use_vllm and VLLM_AVAILABLE
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.llm = None  # vLLM LLM 实例

        if use_vllm and not VLLM_AVAILABLE:
            print("Warning: vLLM requested but not available, falling back to transformers")

    def load(self):
        """加载模型"""
        print(f"Loading teacher model: {self.model_name_or_path}")

        if self.use_vllm:
            self._load_vllm()
        else:
            self._load_transformers()

    def _load_vllm(self):
        """使用 vLLM 加载模型"""
        print(f"Using vLLM with tensor_parallel_size={self.tensor_parallel_size}")

        # 如果用户已设置 CUDA_VISIBLE_DEVICES，则保留用户设置
        # 否则使用前 tensor_parallel_size 个 GPU
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            gpu_ids = ','.join(str(i) for i in range(self.tensor_parallel_size))
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
            print(f"Setting CUDA_VISIBLE_DEVICES={gpu_ids}")
        else:
            print(f"Using existing CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

        dtype_str = "bfloat16" if self.torch_dtype == torch.bfloat16 else "float16"

        # max_model_len = prompt + output，预留 2048 tokens 给 prompt（包含 few-shot examples）
        # 这样可以确保 output 有完整的 max_new_tokens 空间，不受输入长度影响
        max_model_len = self.max_new_tokens + 2048

        self.llm = LLM(
            model=self.model_name_or_path,
            dtype=dtype_str,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=max_model_len,
            max_num_seqs=16,
            enforce_eager=True,
            disable_custom_all_reduce=True,  # 禁用自定义 allreduce 避免 P2P 问题
        )

        self.tokenizer = self.llm.get_tokenizer()
        print(f"Teacher model loaded successfully (vLLM)")

    def _load_transformers(self):
        """使用 transformers 加载模型"""
        print("Using transformers backend")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )

        self.model.eval()
        print(f"Teacher model loaded successfully (transformers)")

    def generate(self, prompt: str, num_samples: int = 1) -> List[str]:
        """
        生成响应（支持多条采样）

        Args:
            prompt: 输入提示
            num_samples: 采样数量

        Returns:
            生成的文本列表
        """
        if self.use_vllm:
            return self._generate_vllm(prompt, num_samples)
        else:
            return self._generate_transformers(prompt, num_samples)

    def _format_prompt_with_chat_template(self, problem: str) -> str:
        """
        使用chat template格式化prompt（包含few-shot示例）

        Args:
            problem: 数学问题文本

        Returns:
            格式化后的prompt字符串
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 添加few-shot示例
        for example in FEW_SHOT_EXAMPLES:
            # User message with example problem
            user_msg = f"""Please solve the following math problem step by step. Show your complete reasoning process, then provide the final answer in \\boxed{{}}.

**Problem:**
{example['problem']}

**Solution:**"""
            messages.append({"role": "user", "content": user_msg})
            # Assistant response with example solution
            messages.append({"role": "assistant", "content": example['solution']})

        # 添加实际问题
        user_content = f"""Please solve the following math problem step by step. Show your complete reasoning process, then provide the final answer in \\boxed{{}}.

**Problem:**
{problem}

**Solution:**"""
        messages.append({"role": "user", "content": user_content})

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return formatted_prompt

    def _extract_problem_from_prompt(self, prompt: str) -> str:
        """
        从原始prompt中提取问题文本

        Args:
            prompt: 原始prompt（可能包含few-shot examples等）

        Returns:
            提取的问题文本
        """
        # 尝试从prompt中提取最后一个Problem:后面的内容
        if "Problem:" in prompt:
            parts = prompt.split("Problem:")
            last_part = parts[-1]
            # 移除Solution:及其后面的内容
            if "Solution:" in last_part:
                last_part = last_part.split("Solution:")[0]
            return last_part.strip()
        return prompt.strip()

    def _generate_vllm(self, prompt: str, num_samples: int = 1) -> List[str]:
        """使用 vLLM 生成单个 prompt"""
        if self.llm is None:
            self.load()

        # 如果启用chat template，重新格式化prompt
        if self.use_chat_template:
            problem = self._extract_problem_from_prompt(prompt)
            formatted_prompt = self._format_prompt_with_chat_template(problem)
        else:
            formatted_prompt = prompt

        sampling_params = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=self.temperature if self.do_sample else 0.0,
            top_p=self.top_p if self.do_sample else 1.0,
            n=num_samples,
        )

        outputs = self.llm.generate([formatted_prompt], sampling_params)

        responses = []
        for output in outputs[0].outputs:
            text = output.text.strip()
            if self.truncate_after_boxed_enabled:
                text = truncate_after_boxed(text)
            responses.append(text)

        return responses

    def _generate_vllm_batch(self, prompts: List[str], num_samples: int = 1) -> List[List[str]]:
        """使用 vLLM 批量生成多个 prompts（更高效）"""
        if self.llm is None:
            self.load()

        # 如果启用chat template，重新格式化所有prompts
        if self.use_chat_template:
            formatted_prompts = []
            for prompt in prompts:
                problem = self._extract_problem_from_prompt(prompt)
                formatted_prompts.append(self._format_prompt_with_chat_template(problem))
        else:
            formatted_prompts = prompts

        sampling_params = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=self.temperature if self.do_sample else 0.0,
            top_p=self.top_p if self.do_sample else 1.0,
            n=num_samples,
        )

        outputs = self.llm.generate(formatted_prompts, sampling_params)

        all_responses = []
        for output in outputs:
            if self.truncate_after_boxed_enabled:
                responses = [truncate_after_boxed(o.text.strip()) for o in output.outputs]
            else:
                responses = [o.text.strip() for o in output.outputs]
            all_responses.append(responses)

        return all_responses

    def _generate_transformers(self, prompt: str, num_samples: int = 1) -> List[str]:
        """使用 transformers 生成"""
        if self.model is None:
            self.load()

        # 如果启用chat template，重新格式化prompt
        if self.use_chat_template:
            problem = self._extract_problem_from_prompt(prompt)
            formatted_prompt = self._format_prompt_with_chat_template(problem)
        else:
            formatted_prompt = prompt

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        ).to(self.model.device)

        generation_config = GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature if self.do_sample else 1.0,
            top_p=self.top_p if self.do_sample else 1.0,
            do_sample=self.do_sample,
            num_return_sequences=num_samples,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
            )

        responses = []
        input_length = inputs["input_ids"].shape[1]
        for i in range(num_samples):
            generated_ids = outputs[i][input_length:]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            text = response.strip()
            if self.truncate_after_boxed_enabled:
                text = truncate_after_boxed(text)
            responses.append(text)

        return responses

    def generate_batch(
        self,
        data: List[Dict],
        prompt_key: str = "prompt",
        output_dir: Optional[str] = None,
        save_interval: int = 10,
        num_samples: Optional[int] = None,
    ) -> List[Dict]:
        """
        批量生成响应（每个问题生成多条回答）

        Args:
            data: 数据列表，每个元素包含 prompt
            prompt_key: 提示字段名
            output_dir: 输出目录（用于断点续传）
            save_interval: 保存间隔
            num_samples: 每个问题采样的回答数量，None 则使用初始化时的值

        Returns:
            包含生成响应的数据列表，每条回答作为单独一条记录
        """
        if self.model is None and self.llm is None:
            self.load()

        num_samples = num_samples or self.num_samples
        results = []

        # 检查是否有断点
        checkpoint_path = None
        start_idx = 0
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            checkpoint_path = os.path.join(output_dir, "checkpoint.jsonl")
            if os.path.exists(checkpoint_path):
                with open(checkpoint_path, 'r', encoding='utf-8') as f:
                    results = [json.loads(line) for line in f]
                # 根据已有结果推断起始索引
                if results:
                    last_problem_idx = results[-1].get("problem_idx", 0)
                    start_idx = last_problem_idx + 1
                print(f"Resuming from checkpoint: problem {start_idx}")

        remaining = len(data) - start_idx
        print(f"Generating {num_samples} responses per problem for {remaining} problems...")
        print(f"Using max_new_tokens={self.max_new_tokens}")
        import time
        start_time = time.time()

        # 如果使用 vLLM，采用批量处理以提高效率
        if self.use_vllm and self.llm is not None:
            data_to_process = data[start_idx:]
            # inference_batch_size 为 None 时全量提交，否则按指定大小分批
            batch_size = self.inference_batch_size or len(data_to_process)

            for batch_start in range(0, len(data_to_process), batch_size):
                batch_end = min(batch_start + batch_size, len(data_to_process))
                batch_items = data_to_process[batch_start:batch_end]
                batch_prompts = [item.get(prompt_key, "") for item in batch_items]

                try:
                    # 批量生成
                    batch_responses = self._generate_vllm_batch(batch_prompts, num_samples=num_samples)
                except Exception as e:
                    print(f"Error in batch generation: {e}")
                    batch_responses = [[""] * num_samples for _ in batch_items]

                # 处理结果
                for i, (item, responses) in enumerate(zip(batch_items, batch_responses)):
                    problem_idx = start_idx + batch_start + i
                    for sample_idx, response in enumerate(responses):
                        result = item.copy()
                        result["response"] = response
                        result["problem_idx"] = problem_idx
                        result["sample_idx"] = sample_idx
                        result["sample_id"] = f"{problem_idx}_{sample_idx}"
                        results.append(result)

                # 进度显示
                processed = batch_end
                elapsed = time.time() - start_time
                if processed > 0:
                    avg_time = elapsed / processed
                    remaining_time = avg_time * (len(data_to_process) - processed)
                    print(f"  [{processed}/{len(data_to_process)}] Avg: {avg_time:.1f}s/sample, ETA: {remaining_time/60:.1f} min")

                # 定期保存（每 save_interval 个样本或处理完成时保存）
                total_processed = start_idx + batch_end
                if checkpoint_path and (total_processed % save_interval < batch_size or batch_end == len(data_to_process)):
                    with open(checkpoint_path, 'w', encoding='utf-8') as f:
                        for r in results:
                            f.write(json.dumps(r, ensure_ascii=False) + '\n')
                    print(f"Checkpoint saved: {len(results)} samples")
        else:
            # 非 vLLM 模式，逐个处理
            for i, item in enumerate(tqdm(data[start_idx:], initial=start_idx, total=len(data))):
                problem_idx = i + start_idx
                prompt = item.get(prompt_key, "")

                try:
                    responses = self.generate(prompt, num_samples=num_samples)
                except Exception as e:
                    print(f"Error generating for problem {problem_idx}: {e}")
                    responses = [""] * num_samples

                # 每条回答作为单独一条记录
                for sample_idx, response in enumerate(responses):
                    result = item.copy()
                    result["response"] = response
                    result["problem_idx"] = problem_idx
                    result["sample_idx"] = sample_idx
                    result["sample_id"] = f"{problem_idx}_{sample_idx}"
                    results.append(result)

                # 定期保存
                if checkpoint_path and (i + 1) % save_interval == 0:
                    with open(checkpoint_path, 'w', encoding='utf-8') as f:
                        for r in results:
                            f.write(json.dumps(r, ensure_ascii=False) + '\n')
                    print(f"Checkpoint saved: {len(results)} samples")

        # 最终保存
        if checkpoint_path:
            with open(checkpoint_path, 'w', encoding='utf-8') as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')

        return results

    def unload(self):
        """卸载模型释放显存"""
        if self.llm is not None:
            del self.llm
            self.llm = None
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        torch.cuda.empty_cache()
        print("Teacher model unloaded")
