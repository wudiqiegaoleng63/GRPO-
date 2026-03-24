import re
from typing import List, Tuple

# ============ 答案提取函数 ============
def extract_answer(response: str) -> str:
    """
    从模型生成的回答中提取最终答案
    
    模型可能生成的格式：
    - "Therefore, the answer is 42."
    - "The result is 42."
    - "So, x = 42."
    - 或者直接 "42"
    
    我们尝试多种方式提取数字
    
    参数:
        response: 模型生成的完整回答
    
    返回:
        提取出的答案（字符串形式），如果提取失败返回空字符串
    """
    # 去除首尾空白
    response = response.strip()
    
    # 方法1: 尝试匹配 GSM8K 格式 "#### 数字"
    match = re.search(r"####\s*(.+)", response)
    if match:
        return match.group(1).strip()
    
    # 方法2: 尝试匹配 "the answer is X" 类模式
    # (?i) 表示忽略大小写
    # \s* 表示任意空白
    # (.+) 捕获答案部分
    patterns = [
        r"(?i)the answer is\s*(.+)",      # "the answer is 42"
        r"(?i)the final answer is\s*(.+)", # "the final answer is 42"
        r"(?i)therefore,?\s*(.+)",        # "therefore, 42"
        r"(?i)so,?\s*(.+)",               # "so, 42"
        r"(?i)result:?\s*(.+)",           # "result: 42"
        r"=\s*(\d+\.?\d*)\s*$",           # "= 42" 在行尾
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            return match.group(1).strip()
    
    # 方法3: 尝试提取最后一个数字
    # \d+ 匹配一个或多个数字
    # \.? 匹配可选的小数点
    # \d* 匹配零个或多个数字
    numbers = re.findall(r"\d+\.?\d*", response)
    if numbers:
        return numbers[-1]  # 返回最后一个数字
    
    # 都没找到，返回空字符串
    return ""


# ============ 答案规范化函数 ============
def normalize_answer(answer: str) -> str:
    """
    规范化答案格式，便于比较
    
    例如：
    - "42" -> "42"
    - "42.0" -> "42"
    - " 42 " -> "42"
    - "$42" -> "42"
    - "42 apples" -> "42"
    
    参数:
        answer: 原始答案字符串
    
    返回:
        规范化后的答案字符串
    """
    # 去除首尾空白
    answer = answer.strip()
    
    # 去除常见符号
    answer = re.sub(r"[$,]", "", answer)
    # $: 美元符号
    # ,: 千位分隔符
    
    # 去除单位（只保留数字）
    # 匹配开头的数字部分
    match = re.match(r"(-?\d+\.?\d*)", answer)
    if match:
        answer = match.group(1)
    
    # 处理小数：如果是整数形式的小数（如 42.0），转为整数
    try:
        num = float(answer)
        # 如果是整数（小数部分为0），转为整数字符串
        if num == int(num):
            return str(int(num))
        else:
            return str(num)
    except ValueError:
        # 转换失败，返回原始字符串
        return answer

# ============ 答案比较函数 ============
def compare_answers(predicted: str, ground_truth: str) -> bool:
    """
    比较预测答案和正确答案是否一致
    
    参数:
        predicted: 模型提取出的答案
        ground_truth: 正确答案
    
    返回:
        True 如果答案一致，False 否则
    """
    # 规范化两个答案
    pred_norm = normalize_answer(predicted)
    truth_norm = normalize_answer(ground_truth)
    
    # 直接比较
    if pred_norm == truth_norm:
        return True
    
    # 尝试数值比较（处理浮点数精度问题）
    try:
        pred_num = float(pred_norm)
        truth_num = float(truth_norm)
        # 允许极小的误差
        return abs(pred_num - truth_num) < 1e-6
    except ValueError:
        # 无法转换为数字，返回 False
        return False
    


def compute_reward(response: str, ground_truth: str) -> float:
    """
    计算单个回答的奖励值
    
    对于数学推理任务：
    - 答案正确：奖励 1.0
    - 答案错误：奖励 0.0
    - 无法提取答案：奖励 0.0
    
    参数:
        response: 模型生成的回答
        ground_truth: 正确答案
    
    返回:
        奖励值（0.0 或 1.0）
    """
    # 从回答中提取答案
    predicted = extract_answer(response)
    
    # 如果无法提取答案，返回 0
    if not predicted:
        return 0.0
    
    # 比较答案
    if compare_answers(predicted, ground_truth):
        return 1.0
    else:
        return 0.0
    
# ============ 批量奖励计算函数 ============
def compute_rewards_batch(
    responses: List[str],
    ground_truth: str
) -> List[float]:
    """
    批量计算多个回答的奖励值
    
    用于 GRPO 的组采样：同一个问题的多个回答
    
    参数:
        responses: 模型生成的多个回答（列表）
        ground_truth: 正确答案
    
    返回:
        奖励值列表，长度与 responses 相同
    """
    rewards = []
    for response in responses:
        reward = compute_reward(response, ground_truth)
        rewards.append(reward)
    return rewards

# ============ 组内优势计算函数 ============
def compute_advantages(rewards: List[float]) -> List[float]:
    """
    计算组内相对优势（GRPO 核心）
    
    GRPO 的关键创新：不需要单独的奖励模型
    而是在组内比较，计算相对优势
    
    公式：
    advantage_i = (reward_i - mean) / std
    
    这样：
    - 高于平均的回答获得正优势
    - 低于平均的回答获得负优势
    
    参数:
        rewards: 奖励值列表
    
    返回:
        优势值列表
    """
    import numpy as np
    
    # 转换为 numpy 数组
    rewards_np = np.array(rewards)
    
    # 计算均值和标准差
    mean = np.mean(rewards_np)
    std = np.std(rewards_np)
    
    # 防止除零（所有奖励相同时）
    if std < 1e-8:
        # 所有奖励相同，优势都为 0
        return [0.0] * len(rewards)
    
    # 计算标准化优势
    advantages = (rewards_np - mean) / std
    
    return advantages.tolist()

# ============ 测试代码 ============
if __name__ == "__main__":
    print("=" * 60)
    print("奖励函数测试")
    print("=" * 60)
    
    # 测试答案提取
    print("\n【测试答案提取】")
    test_responses = [
        "The answer is 42.",
        "Therefore, the result is 42.",
        "So x = 42 #### 42",
        "After calculation, we get 42.",
        "= 42",
    ]
    
    for resp in test_responses:
        extracted = extract_answer(resp)
        print(f"回答: '{resp}' -> 提取: '{extracted}'")
    
    # 测试答案比较
    print("\n【测试答案比较】")
    test_cases = [
        ("42", "42"),       # 相同
        ("42.0", "42"),     # 小数 vs 整数
        ("$42", "42"),      # 带符号
        ("42.5", "42.5"),   # 小数
        ("43", "42"),       # 不同
    ]
    
    for pred, truth in test_cases:
        result = compare_answers(pred, truth)
        print(f"预测: '{pred}' vs 正确: '{truth}' -> {result}")
    
    # 测试奖励计算
    print("\n【测试奖励计算】")
    ground_truth = "72"
    responses = [
        "The answer is 72.",      # 正确
        "So the result is 42.",   # 错误
        "Therefore, 72.",         # 正确
        "The answer is 100.",     # 错误
    ]
    
    rewards = compute_rewards_batch(responses, ground_truth)
    print(f"正确答案: {ground_truth}")
    for resp, reward in zip(responses, rewards):
        print(f"回答: '{resp}' -> 奖励: {reward}")
    
    # 测试优势计算
    print("\n【测试优势计算】")
    advantages = compute_advantages(rewards)
    print(f"奖励: {rewards}")
    print(f"优势: {[f'{a:.3f}' for a in advantages]}")
    # 解释：
    # 正确答案（奖励1）的优势应为正
    # 错误答案（奖励0）的优势应为负
    
    print("\n" + "=" * 60)



