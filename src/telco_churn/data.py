import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from .config import RANDOM_STATE


def prepare_churn_data(csv_path):
    """读取原始 CSV，清洗 ``TotalCharges`` 并按固定种子分层划分训练/测试集。

    空白 ``TotalCharges`` 只在 ``tenure == 0`` 时填 0（新客户尚未产生累计消费）；
    其它行出现空白或无法解析的取值属于数据异常，直接抛出 ``ValueError``，避免被静默当成 0。
    """
    df = pd.read_csv(csv_path)

    df_clean = df.copy()

    # 把只有空格或是空字符串的格子统一转成 NaN
    df_clean["TotalCharges"] = df_clean["TotalCharges"].replace(r"^\s*$", np.nan, regex=True)

    # 强制转成数值型；无法转换的值变成 NaN
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")

    missing_mask = df_clean["TotalCharges"].isna()
    # print(missing_mask)

    # 作为安全检查，确认这些缺失行的 tenure 都 = 0
    anomalous = df_clean.loc[missing_mask & ~df_clean["tenure"].eq(0), "tenure"]
    if not anomalous.empty:
        raise ValueError(
            "TotalCharges 缺失但 tenure != 0 的记录共 "
            f"{len(anomalous)} 条，不能按 0 填充：{anomalous.index[:5].tolist()}"
        )

    # 把TotalCharges缺失值补为 0
    df_clean.loc[missing_mask, "TotalCharges"] = 0

    X = df_clean.drop(columns=["customerID", "Churn"])
    y = df_clean["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y  #  保证训练集和测试集两边正负样本比例与总体一致（Churn 不平衡，不 stratify 可能切出分布偏差的测试集）
    )

    return df_clean, X_train, X_test, y_train, y_test
