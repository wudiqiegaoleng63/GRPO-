# GRPO 训练 Qwen3.5-0.8B 项目总结

## 项目概述

本项目使用 GRPO (Group Relative Policy Optimization) 方法对 Qwen3.5-0.8B 模型进行微调，目标是提升模型的数学推理能力。

## 硬件约束

- GPU: 单张消费级 GPU，≤8GB 显存
- 解决方案: 4-bit 量化 + QLoRA + 梯度检查点

## 技术栈

- PyTorch: 深度学习框架
- Transformers: Hugging Face 模型库
- TRL: Transformer Reinforcement Learning (GRPO 训练器)
- PEFT: Parameter-Efficient Fine-Tuning (LoRA)
- bitsandbytes: 4-bit 量化

## 项目结构

```
grpo试炼/
├── env                    # 模型路径配置
├── config.py              # 全局配置管理
├── dataset.py             # 数据集加载与预处理
├── reward.py              # 奖励函数
├── train.py               # GRPO 训练主脚本
├── evaluate.py            # 训练后评估
├── requirements.txt       # 依赖列表
└── outputs/               # 训练输出
    ├── final_model/       # LoRA 权重
    └── evaluation_results.json  # 评估结果
```

## 关键配置参数

### 模型配置
- 量化: 4-bit NF4
- 计算类型: bfloat16
- 双重量化: 启用

### LoRA 配置
- rank: 16
- alpha: 32
- dropout: 0.05
- 目标模块: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

### GRPO 配置
- 组大小 (num_generations): 4
- KL 系数 (beta): 0.05

### 训练配置
- 学习率: 2e-5
- 批次大小: 1
- 梯度累积: 16
- 等效批次: 16
- 优化器: adamw_8bit
- 混合精度: BF16

## 使用方法

### 1. 安装依赖
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. 验证环境
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. 运行训练
```bash
python train.py
```

### 4. 运行评估
```bash
python evaluate.py
```

## GRPO 原理简述

GRPO (Group Relative Policy Optimization) 是一种强化学习微调方法：

1. **组采样**: 对同一个问题，模型生成 N 个不同的回答
2. **奖励计算**: 使用规则/模型给每个回答打分
3. **组内比较**: 计算相对优势 (advantage = (reward - mean) / std)
4. **策略更新**: 表现好的回答获得正向激励

**优点**: 不需要单独训练奖励模型，节省资源

## 奖励函数设计

对于 GSM8K 数学推理任务：
- 从模型回答中提取最终答案
- 与正确答案比较
- 正确: 奖励 1.0，错误: 奖励 0.0

答案提取方法：
1. 匹配 GSM8K 格式 "#### 数字"
2. 匹配 "the answer is X" 类模式
3. 提取最后一个数字

## 显存优化技巧

1. **4-bit 量化**: 将模型权重从 16-bit 压缩到 4-bit
2. **LoRA**: 只训练少量参数（约 0.3%）
3. **梯度检查点**: 用时间换空间
4. **8-bit 优化器**: adamw_8bit
5. **小批次 + 梯度累积**: 模拟大批次训练

## 常见问题

### Q: 训练太慢怎么办？
A: 减少 num_samples 和 max_steps 进行快速测试

### Q: 显存不足 (OOM) 怎么办？
A:
- 减少 num_generations（组大小）
- 减少 max_new_tokens
- 确保 gradient_checkpointing 已启用

### Q: 如何使用训练后的模型？
A:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载基础模型
model = AutoModelForCausalLM.from_pretrained("模型路径")
# 加载 LoRA 权重
model = PeftModel.from_pretrained(model, "outputs/final_model")
```

## 后续优化方向

1. **增加训练数据量**: 使用更多 GSM8K 数据
2. **调整超参数**: 尝试不同的学习率、组大小
3. **多数据集训练**: 结合 MATH、CodeContests 等
4. **更长的训练**: 增加 epochs 或 steps
5. **评估更多指标**: 除了准确率，还可评估推理步骤质量

## 参考资源

- [TRL 文档](https://huggingface.co/docs/trl)
- [PEFT 文档](https://huggingface.co/docs/peft)
- [GSM8K 数据集](https://huggingface.co/datasets/openai/gsm8k)
- [Qwen3.5 模型](https://huggingface.co/Qwen)

---

项目创建时间: 2026-03-24