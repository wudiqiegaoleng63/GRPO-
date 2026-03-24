"""
模型评估脚本
============
评估训练后模型的数学推理能力。

评估流程：
1. 加载基础模型 + LoRA 权重
2. 加载 GSM8K 测试集
3. 模型生成回答
4. 提取答案并计算准确率

对比评估：
- 可以评估原始模型（无 LoRA）
- 可以评估训练后模型（有 LoRA）
"""

# ============ 导入必要的库 ============
import torch
import re
import json
from tqdm import tqdm
# tqdm: 进度条库

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
# PeftModel: 用于加载 LoRA 权重

from config import config
from dataset import load_gsm8k_dataset
from reward import extract_answer, compare_answers


# ============ 模型加载函数 ============
def load_model_for_eval(lora_path: str = None):
    """
    加载模型用于评估

    参数:
        lora_path: LoRA 权重路径
            - None: 只加载基础模型（评估原始能力）
            - 路径: 加载基础模型 + LoRA 权重（评估训练后能力）

    返回:
        model: 模型
        tokenizer: 分词器
    """
    print("=" * 60)
    print("加载模型...")
    print("=" * 60)

    # ---------- 1. 量化配置 ----------
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=config.model.load_in_4bit,
        bnb_4bit_quant_type=config.model.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=getattr(torch, config.model.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=config.model.bnb_4bit_use_double_quant,
    )

    # ---------- 2. 加载分词器 ----------
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---------- 3. 加载基础模型 ----------
    print(f"加载基础模型: {config.model.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=getattr(torch, config.model.bnb_4bit_compute_dtype),
    )

    # ---------- 4. 加载 LoRA 权重（如果有） ----------
    if lora_path:
        print(f"加载 LoRA 权重: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        print("LoRA 权重加载完成")
    else:
        print("不加载 LoRA 权重，评估原始模型")

    # ---------- 5. 设置为评估模式 ----------
    model.eval()
    # eval() 模式：关闭 dropout 等，确保推理结果一致

    print("=" * 60)

    return model, tokenizer


# ============ 单样本推理函数 ============
def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """
    让模型生成回答

    参数:
        model: 模型
        tokenizer: 分词器
        prompt: 输入提示词
        max_new_tokens: 最大生成长度

    返回:
        生成的回答文本
    """
    # 将文本转换为 token ID
    inputs = tokenizer(prompt, return_tensors="pt")
    # return_tensors="pt": 返回 PyTorch 张量

    # 将输入移动到模型所在设备（GPU）
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # 生成回答
    # torch.no_grad(): 不计算梯度，节省显存
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,      # 使用采样
            temperature=0.7,     # 温度
            top_p=0.9,           # nucleus sampling
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 解码生成的 token
    # outputs[0]: 第一个样本的输出
    # skip_special_tokens=True: 跳过特殊 token（如 <pad>, <eos>）
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 去掉 prompt 部分，只保留生成的回答
    # 模型输出 = prompt + 生成的回答
    if response.startswith(prompt):
        response = response[len(prompt):].strip()

    return response


# ============ 评估函数 ============
def evaluate_model(model, tokenizer, dataset, num_samples: int = None) -> dict:
    """
    评估模型在数据集上的准确率

    参数:
        model: 模型
        tokenizer: 分词器
        dataset: 数据集
        num_samples: 评估样本数量（None 表示全部）

    返回:
        评估结果字典，包含准确率等指标
    """
    # 确定评估数量
    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))

    print(f"\n开始评估，样本数: {total}")
    print("-" * 60)

    # 统计变量
    correct = 0
    total_samples = 0
    results = []  # 保存详细结果

    # 遍历数据集
    for i in tqdm(range(total), desc="评估中"):
        sample = dataset[i]
        prompt = sample["prompt"]
        ground_truth = sample["ground_truth"]

        # 生成回答
        response = generate_response(model, tokenizer, prompt)

        # 提取答案
        predicted = extract_answer(response)

        # 比较答案
        is_correct = compare_answers(predicted, ground_truth)

        # 统计
        if is_correct:
            correct += 1
        total_samples += 1

        # 保存结果
        results.append({
            "index": i,
            "prompt": prompt[:100] + "...",  # 截断显示
            "ground_truth": ground_truth,
            "predicted": predicted,
            "response": response[:200] + "...",  # 截断显示
            "correct": is_correct,
        })

        # 每 10 个样本打印一次当前准确率
        if (i + 1) % 10 == 0:
            current_acc = correct / total_samples * 100
            print(f"进度: {i+1}/{total}, 当前准确率: {current_acc:.2f}%")

    # 计算最终准确率
    accuracy = correct / total_samples * 100

    print("-" * 60)
    print(f"评估完成！")
    print(f"总样本数: {total_samples}")
    print(f"正确数: {correct}")
    print(f"准确率: {accuracy:.2f}%")

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total_samples,
        "results": results,
    }


# ============ 主评估函数 ============
def main():
    """
    主评估流程
    """
    print("\n" + "=" * 60)
    print("GRPO 训练后模型评估")
    print("=" * 60)

    # ---------- 1. 加载测试数据集 ----------
    print("\n加载测试数据集...")
    test_dataset = load_gsm8k_dataset(split="test", num_samples=50)
    # 使用 50 条测试数据（可根据需要调整）

    # ---------- 2. 评估原始模型 ----------
    print("\n" + "=" * 60)
    print("评估原始模型（无 LoRA）")
    print("=" * 60)

    base_model, tokenizer = load_model_for_eval(lora_path=None)
    base_results = evaluate_model(base_model, tokenizer, test_dataset, num_samples=50)

    # 清理显存
    del base_model
    torch.cuda.empty_cache()

    # ---------- 3. 评估训练后模型 ----------
    print("\n" + "=" * 60)
    print("评估训练后模型（有 LoRA）")
    print("=" * 60)

    lora_path = "outputs/final_model"  # LoRA 权重路径

    try:
        trained_model, tokenizer = load_model_for_eval(lora_path=lora_path)
        trained_results = evaluate_model(trained_model, tokenizer, test_dataset, num_samples=50)
    except Exception as e:
        print(f"加载训练后模型失败: {e}")
        print("请确保已运行训练脚本，且 LoRA 权重保存在 outputs/final_model")
        return

    # ---------- 4. 对比结果 ----------
    print("\n" + "=" * 60)
    print("评估结果对比")
    print("=" * 60)
    print(f"原始模型准确率:   {base_results['accuracy']:.2f}%")
    print(f"训练后模型准确率: {trained_results['accuracy']:.2f}%")
    print(f"提升:             {trained_results['accuracy'] - base_results['accuracy']:.2f}%")
    print("=" * 60)

    # ---------- 5. 保存结果 ----------
    output_file = "outputs/evaluation_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "base_model": {
                "accuracy": base_results["accuracy"],
                "correct": base_results["correct"],
                "total": base_results["total"],
            },
            "trained_model": {
                "accuracy": trained_results["accuracy"],
                "correct": trained_results["correct"],
                "total": trained_results["total"],
            },
        }, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_file}")


# ============ 程序入口 ============
if __name__ == "__main__":
    main()