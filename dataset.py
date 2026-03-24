# 加载 GSM8K 数据集并格式化为训练所需格式

from datasets import load_dataset

from typing import Dict, Any, List, Tuple

import re

from config import config

# 答案提取函数
def extract_ground_truth(answer_text: str) -> str:
    # 提取 GSM8K answer字段中的最终答案
    match = re.search(r"####\s*(.+)", answer_text)
    
    if match:
        # 如果匹配成功，返回捕获组的内容
        # strip() 去除首尾空白
        return match.group(1).strip()
    else:
        # 如果没找到，返回空字符串
        # 这种情况理论上不应该发生
        return ""
# prompt 格式函数
def format_prompt(question: str) -> str:
    """
    将问题格式化为完整的 Prompt
    
    使用 config 中定义的模板，填入问题内容
    
    参数:
        question: 数学问题文本
    
    返回:
        格式化后的完整 Prompt
    """
    # 从配置获取模板
    template = config.dataset.prompt_template
    system_prompt = config.dataset.system_prompt
    
    # 使用字符串的 format 方法填充模板
    # {system_prompt} 和 {question} 会被替换
    prompt = template.format(
        system_prompt=system_prompt,
        question=question
    )
    
    return prompt

# ============ 数据预处理函数 ============
def preprocess_example(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    预处理单个数据样本
    
    原始数据：
        {"question": "...", "answer": "...#### 123"}
    
    处理后：
        {
            "prompt": "Solve this...Problem: ...Solution:",
            "ground_truth": "123"
        }
    
    参数:
        example: 原始数据样本（字典）
    
    返回:
        处理后的数据样本（字典）
    """
    # 提取问题和答案
    question = example["question"]
    answer = example["answer"]
    
    # 格式化 Prompt
    prompt = format_prompt(question)
    
    # 提取正确答案
    ground_truth = extract_ground_truth(answer)
    
    # 返回处理后的数据
    return {
        "prompt": prompt,           # 模型输入
        "ground_truth": ground_truth,  # 用于计算奖励
        "original_question": question,  # 保留原始问题（可选）
        "original_answer": answer,      # 保留原始答案（可选）
    }

# ============ 数据集加载函数 ============
def load_gsm8k_dataset(
    split: str = "train",
    num_samples: int = None
) -> Any:
    """
    加载 GSM8K 数据集
    
    参数:
        split: 数据集划分
            - "train": 训练集（7473 条）
            - "test": 测试集（1319 条）
        num_samples: 加载的样本数量
            - None: 加载全部
            - 整数: 只加载指定数量（用于快速测试）
    
    返回:
        Hugging Face Dataset 对象
    """
    print(f"正在加载 GSM8K 数据集 ({split} split)...")
    
    # 使用 load_dataset 加载数据
    # "openai/gsm8k": 数据集 ID
    # "main": GSM8K 的 split 名称（不是标准的 train/test）
    dataset = load_dataset(
        "openai/gsm8k",
        "main",  # GSM8K 使用的配置名
        split=split,
        trust_remote_code=True  # 某些数据集需要此参数
    )
    
    print(f"原始数据集大小: {len(dataset)}")
    
    # 如果指定了样本数量，只取前 N 条
    if num_samples is not None:
        dataset = dataset.select(range(min(num_samples, len(dataset))))
        print(f"选取样本数: {len(dataset)}")
    
    # 使用 map 函数批量预处理数据
    # map 会遍历每个样本，应用 preprocess_example 函数
    # remove_columns: 删除原始列，只保留处理后的列
    dataset = dataset.map(
        preprocess_example,
        remove_columns=["question", "answer"]
    )
    
    print(f"预处理完成，数据集大小: {len(dataset)}")
    
    return dataset


# ============ 查看数据样本的辅助函数 ============
def show_sample(dataset: Any, index: int = 0) -> None:
    """
    打印数据样本，用于调试和验证
    
    参数:
        dataset: 数据集对象
        index: 要查看的样本索引
    """
    sample = dataset[index]
    
    print("\n" + "=" * 60)
    print(f"样本 #{index}")
    print("=" * 60)
    
    print("\n【Prompt】:")
    print(sample["prompt"])
    
    print("\n【Ground Truth】:")
    print(sample["ground_truth"])
    
    if "original_question" in sample:
        print("\n【Original Question】:")
        print(sample["original_question"])
    
    print("=" * 60)

# # ============ 测试代码 ============
# if __name__ == "__main__":
#     # 加载一小部分数据测试
#     print("测试数据集加载...\n")
    
#     # 只加载 5 条数据测试
#     train_dataset = load_gsm8k_dataset(split="train", num_samples=5)
    
#     # 查看第一条数据
#     show_sample(train_dataset, index=0)
    
#     # 查看数据集字段
#     print("\n数据集字段:", train_dataset.column_names)
    
#     # 验证答案提取函数
#     print("\n测试答案提取:")
#     test_answer = "Janet sells 16 eggs. She keeps 3. She sells 16-3=13 eggs. #### 13"
#     extracted = extract_ground_truth(test_answer)
#     print(f"原始答案: {test_answer}")
#     print(f"提取结果: '{extracted}'")

