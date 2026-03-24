import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOConfig, GRPOTrainer
import os
from config import config
from dataset import load_gsm8k_dataset
from reward import compute_reward

# 显存优化设置
def setup_memory_optimization():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # 清空 CUDA 缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("已清空 CUDA 缓存")


#  模型加载函数

def load_model_and_tokenizer():
    # 1.配置量化参数
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=config.model.load_in_4bit,                # 4-bit 量化

        bnb_4bit_quant_type=config.model.bnb_4bit_quant_type, #量化类型

        # 计算数值类型
        bnb_4bit_compute_dtype=getattr(torch, config.model.bnb_4bit_compute_dtype),
        # 双重量化
        bnb_4bit_use_double_quant=config.model.bnb_4bit_use_double_quant
    )

    # 2.加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_path,
        trust_remote_code=True,
        use_fast=True,
    )

    # 设置padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"分词器加载完成，词表大小: {len(tokenizer)}")

    # 加载模型

    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=getattr(torch, config.model.bnb_4bit_compute_dtype),
        # 数据类型
        attn_implementation="eager",  # 注意力实现方式
    )
    print(f"模型加载完成")


    # 4.启用梯度检查点
    if config.training.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # 5.配置LoRA
    print("\n配置 LoRA...")
    
    lora_config = LoraConfig(
        r=config.lora.r,  # LoRA 秩
        lora_alpha=config.lora.lora_alpha,  # 缩放因子
        lora_dropout=config.lora.lora_dropout,  # Dropout
        bias=config.lora.bias,  # 偏置处理
        task_type=TaskType.CAUSAL_LM,  # 任务类型
        target_modules=config.lora.target_modules,  # 目标模块
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    return model, tokenizer


# ============ GRPO 配置函数 ============
def create_grpo_config():
    grpo_config = GRPOConfig(
        output_dir=config.training.output_dir,
        # 批次设置
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,

        # 学习率设置
        learning_rate=config.training.learning_rate,
        warmup_ratio=config.training.warmup_ratio,

        # 训练轮数
        num_train_epochs=config.training.num_train_epochs,
        max_steps=config.training.max_steps,

        # 显存优化
        gradient_checkpointing=config.training.gradient_checkpointing,
        optim=config.training.optim,
        bf16=config.training.bf16,
        fp16=config.training.fp16,

        # 日志与保存
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,

        # 其他
        seed=config.training.seed,
        dataloader_num_workers=config.training.dataloader_num_workers,

        # GRPO 特有参数
        num_generations=config.grpo.num_generations,
        beta=config.grpo.beta,

        # 报告方式
        report_to="none",
    )
    print(f"GRPO 组大小: {config.grpo.num_generations}")
    print(f"KL 系数: {config.grpo.beta}")
    
    return grpo_config

# 奖励函数（GRPOTrainer 要求的格式）
def reward_function(prompts: list, completions: list, **kwargs) -> list:
    """
    GRPO 训练器需要的奖励函数

    参数:
        prompts: 输入的 prompt 列表
        completions: 模型生成的完成内容列表

    返回:
        奖励值列表
    """
    rewards = []

    # 从 kwargs 中获取 ground_truth（如果有）
    ground_truths = kwargs.get("ground_truth", None)

    for i, completion in enumerate(completions):
        # 提取模型回答中的数字
        numbers = re.findall(r"####\s*(\d+)", completion)
        if not numbers:
            numbers = re.findall(r"(?:answer|result)\s*(?:is|=)\s*(\d+)", completion, re.IGNORECASE)
        if not numbers:
            numbers = re.findall(r"(\d+\.?\d*)", completion)

        # 如果有 ground_truth，进行精确比较
        if ground_truths and i < len(ground_truths):
            gt = ground_truths[i]
            if numbers:
                predicted = numbers[-1] if isinstance(numbers[-1], str) else str(numbers[-1])
                # 规范化比较
                pred_num = re.sub(r"[^\d.]", "", predicted)
                gt_num = re.sub(r"[^\d.]", "", str(gt))
                if pred_num == gt_num:
                    rewards.append(1.0)
                else:
                    rewards.append(0.0)
            else:
                rewards.append(0.0)
        else:
            # 没有ground_truth时，简单奖励有数字的回答
            if numbers:
                rewards.append(1.0)
            else:
                rewards.append(0.0)

    return rewards



def train():
    # 1.显存优化设置
    setup_memory_optimization()
    # 2.加载模型和分词器
    model, tokenizer = load_model_and_tokenizer()
    # 3.加载数据集（先用小数据集测试）
    train_dataset = load_gsm8k_dataset(
        split='train',
        num_samples=100  # 只用 100 条数据快速测试
    )
    # 4. GRPO配置
    grpo_config = create_grpo_config()

    # 5.创建GRPO训练器
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_function,  # 奖励函数
    )

# ---------- 6. 开始训练 ----------
    print("\n" + "=" * 60)
    print("开始训练！")
    print("=" * 60)
    
    # 训练
    trainer.train()
    
    # ---------- 7. 保存模型 ----------
    print("\n保存模型...")
    
    # 保存 LoRA 权重
    output_path = os.path.join(config.training.output_dir, "final_model")
    trainer.model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    print(f"模型已保存到: {output_path}")
    print("=" * 60)
    print("训练完成！")
    print("=" * 60)


# ============ 程序入口 ============
if __name__ == "__main__":
    # 检查 CUDA 是否可用
    print("检查 GPU...")
    if torch.cuda.is_available():
        print(f"GPU 可用: {torch.cuda.get_device_name(0)}")
        print(f"显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("警告: 未检测到 GPU，训练将非常慢！")
    
    # 开始训练
    train()








































