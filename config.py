from dataclasses import dataclass, field
from typing import List, Optional
import os

@dataclass
class ModelConfig:
    model_path: str = r"C:\Users\li\Desktop\qwen\Qwen3___5-0___8B"
    model_name: str = "Qwen3.5-0.8B"

    # 量化
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"

    bnb_4bit_compute_dtype: str = "bfloat16"

    bnb_4bit_use_double_quant: bool = True  

# Lora类
@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"

    task_type: str = "CAUSAL_LM"

    # 目标模块
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            # fnn层
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


# GRPO类
@dataclass
class GRPOConfig:
    # 生成参数
    num_generations: int = 4 #一个问题回答个数

    max_new_tokens: int = 512 #每个问题回答最大token数

    temperature: float = 0.7

    top_p: float = 0.9

    #GRPO 特有参数
    beta: float = 0.05 #kl惩罚系数

    gamma: float = 1.0 #折扣因子


# 训练配置
@dataclass
class TrainingConfig:

    output_dir: str = "outputs"

    # 批次设置
    per_device_train_batch_size: int = 1

    gradient_accumulation_steps: int = 16 #梯度累计步数

    # 学习率配置
    learning_rate: float = 2e-5

    lr_scheduler_type: str = "cosine"

    warmup_ratio: float = 0.1

    # 训练次数
    num_train_epochs: int = 1

    max_steps: int = 20  # 快速测试：只训练 20 步

    # 显存优化
    gradient_checkpointing: bool = True

    optim: str = "adamw_8bit" #优化器类型

    fp16: bool = False  # 不使用 FP16

    bf16: bool = True

    # 日志与保存
    logging_steps: int = 10

    save_steps: int = 100

    save_total_limit: int = 3

    seed: int = 42

    dataloader_num_workers: int = 0

# 数据集配置
@dataclass
class DatasetConfig:

    dataset_name: str = "openai/gsm8k"

    dataset_split: str = "main"

    # prompt 模板
    system_prompt: str = (
        "Solve this math problem step by step. "
        "Show your reasoning clearly."
    )

    prompt_template: str = """{system_prompt}

        Problem: {question}

        Solution:"""
    # 数据处理
    max_prompt_length: int = 512

# 总配置类
@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    # 模型配置实例
    
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    # LoRA 配置实例
    
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    # GRPO 配置实例
    
    training: TrainingConfig = field(default_factory=TrainingConfig)
    # 训练配置实例
    
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # 数据集配置实例

    @classmethod
    def from_env(cls) -> "Config":
        config = cls()  # 创建默认配置实例
        
        # 读取 env 文件
        env_path = os.path.join(os.path.dirname(__file__), "env")
        # os.path.dirname(__file__): 获取当前文件所在目录
        # os.path.join(): 拼接路径
        
        if os.path.exists(env_path):
            # 检查文件是否存在
            with open(env_path, "r", encoding="utf-8") as f:
                # 打开文件，指定 UTF-8 编码
                # with 语句会自动关闭文件
                
                for line in f:
                    # 逐行读取
                    line = line.strip()
                    # 去除首尾空白字符
                    
                    if line.startswith("model_path="):
                        # 检查是否是模型路径行
                        value = line.split("=", 1)[1].strip('"')
                        # split("=", 1): 只分割第一个等号
                        # strip('"'): 去除两端引号
                        config.model.model_path = value
                        
                    elif line.startswith("model_name="):
                        value = line.split("=", 1)[1].strip('"')
                        config.model.model_name = value
        
        return config

config = Config.from_env()

# if __name__ == "__main__":
   
#     cfg = Config.from_env()
#     print("=" * 50)
#     print("GRPO 训练配置")
#     print("=" * 50)
#     print(f"\n模型路径: {cfg.model.model_path}")
#     print(f"LoRA Rank: {cfg.lora.r}")
#     print(f"GRPO 组大小: {cfg.grpo.num_generations}")
#     print(f"学习率: {cfg.training.learning_rate}")
#     print(f"批次大小: {cfg.training.per_device_train_batch_size}")
#     print(f"梯度累积: {cfg.training.gradient_accumulation_steps}")
#     print(f"等效批次: {cfg.training.per_device_train_batch_size * cfg.training.gradient_accumulation_steps}")
#     print(f"\n数据集: {cfg.dataset.dataset_name}")
#     print(f"最大生成长度: {cfg.grpo.max_new_tokens}")
#     print("=" * 50)

