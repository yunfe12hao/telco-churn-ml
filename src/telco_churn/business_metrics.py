import numpy as np
import pandas as pd

from .config import POSITIVE_LABEL


def calculate_top_k_metrics(risk_df, k, positive_label=POSITIVE_LABEL):
    """风险排序前 k 名的客户业务指标计算。
       函数有一个输入约定，即 risk_df 已经按照风险评分降序排列,这里有意不在函数内部重新排序，因为我们将风险排序与业务指标计算视为两个不同的职责。
    """

    # 1. 检查 K 的合法性
    if not 1 <= k <= len(risk_df):
        raise ValueError("k 必须介于 1 与客户数量之间。")

    # 2. 获取总体客户信息
    total_customers = len(risk_df)  # N

    total_positive = (risk_df["ActualChurn"] == positive_label).sum()   # P

    if total_positive == 0:
        raise ValueError("未找到正类客户。")

    # 3. 筛选风险排名前 K 名的客户
    top_k = risk_df.head(k)  # K

    # 4. 统计真实流失客户数量
    tp_k = (top_k["ActualChurn"] == positive_label).sum()   # TP_k

    # 5. 计算业务指标
    contract_rate = k / total_customers

    baseline_rate = total_positive / total_customers

    precision_at_k = tp_k / k

    recall_at_k = tp_k / total_positive

    lift_at_k = recall_at_k /  contract_rate

    # 6. 返回结果
    return {
        "K": k,
        "Contact Rate": contract_rate,
        "True Positives": tp_k,
        "Baseline Rate": baseline_rate,
        "Precision@K": precision_at_k,
        "Recall@K": recall_at_k,
        "Lift@K": lift_at_k
    }


def calculate_ranking_metrics(risk_df, positive_label=POSITIVE_LABEL):
    """为所有排名位置计算累积指标。

    risk_df 必须按风险评分降序排列。
    """
    # 1. 将真实标签转换为二进制数组
    y_binary = (risk_df["ActualChurn"] == positive_label).to_numpy(dtype=int)

    # 2. 获取总体信息
    total_customers = len(y_binary)
    total_positive = y_binary.sum()

    if total_customers == 0:
        raise ValueError("没找到任何客户.")

    if total_positive == 0:
        raise ValueError("没找到正类客户。")

    baseline_rate = total_positive / total_customers

    # 3. 生成所有 K 值
    k_values = np.arange(1, total_customers + 1)

    # 4. 计算累计真实流失客户数量
    cumulative_tp = np.cumsum(y_binary)

    # 5. 向量化计算业务指标
    contact_rate = k_values / total_customers
    precision_at_k = cumulative_tp / k_values
    recall_at_k = cumulative_tp / total_positive
    lift_at_k = precision_at_k / baseline_rate

    # 6. 整理计算结果
    metrics_df = pd.DataFrame({
        "K": k_values,
        "Contact Rate": contact_rate,
        "True Positives": cumulative_tp,
        "Baseline Rate": baseline_rate,
        "Precision@K": precision_at_k,
        "Recall@K": recall_at_k,
        "Lift@K": lift_at_k
    })
    return metrics_df
