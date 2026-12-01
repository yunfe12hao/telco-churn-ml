import numpy as np
import pandas as pd


def build_risk_ranking(
    customer_ids,
    y_true,
    probabilities
):
    """建造客户风险排序表"""

    # 1. 检查输入数据是否对齐
    if not customer_ids.index.equals(y_true.index):
        raise ValueError(
            "客户 ID 与标签的索引必须一致。"
        )

    if len(y_true) != len(probabilities):
        raise ValueError(
            "标签与概率的长度必须相同。"
        )

    # 2. 创建风险表
    risk_df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "ActualChurn": y_true,
            "ChurnProbability": probabilities
        },
        index=y_true.index
    )

    # 3. 按风险评分降序排列
    risk_df = (
        risk_df
        .sort_values(
            ["ChurnProbability", "customerID"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    # 4. 添加风险排名
    risk_df["RiskRank"] = np.arange(
        1, len(risk_df) + 1
    )

    return risk_df