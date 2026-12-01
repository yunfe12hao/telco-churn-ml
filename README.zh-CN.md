# 电信客户流失 —— 风险预测与挽留优先级排序

[English](README.md) | 简体中文

基于 IBM Telco Customer Churn 数据集（7,043 名客户，26.5% 流失）的流失风险排序项目。
在同一套分层五折协议下比较三个分类模型，把 Champion 模型的折外（OOF）评分转为受联系容量
约束的优先联系名单，并用 SQL 做多维分群交叉分析。

## 摘要

- **排序质量。** 逻辑回归在训练集上的**五折 CV ROC-AUC 为 0.8461**，在留出测试集上为
  **0.8420**（Average Precision 0.6337，正类占比 26.5%）。
- **小名单表现。** **K = 100**（训练集的 1.8%）时，OOF 名单命中 **89 / 1,495** 名真实流失
  客户 —— Precision@100 **0.89**，Lift@100 **3.35**。
- **容量权衡。** **K = 2,000**（训练集的 35.5%）时同一排序仍能命中 **1,112** 名流失客户，
  即 **74.4% recall**，Lift@2000 **2.10**。
- **风险集中在哪。** 训练集中，入网 12 个月以内的月度合同客户流失率 **51.1%**（1,594 人，
  814 名流失），这一个分群就占全部流失客户的 **54.4%**；Top-500 名单全部来自月度合同。

> 所有业务数字都是训练集上的**识别（identification）**结果（OOF 预测），衡量的是联系名单
> 里包含多少真实流失客户，而不是挽留活动能留住多少人。

## 业务问题

挽留团队每月只能联系很小一部分客户，而整体观测流失率为 26.5%。由此产生两个问题：

1. 流失风险能否排序到「用很短的名单就能聚集远高于随机选择的流失客户」？
2. 如果能，有限的联系容量应该分给哪些分群？

全文使用 **K = 500** 作为示例性的月度联系容量（训练集的 8.9%）。它是场景参数，**不是**
优化出来或推荐的数值。本次交付的是风险排序与分群视角；某个干预是否真的留住了客户，不在
本项目范围内（见「局限」）。

## 数据集

| 项目 | 内容 |
| --- | --- |
| 来源 | IBM 示例数据 "Telco Customer Churn"，常见镜像为 [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| 原始形状 | 7,043 行 × 21 列 |
| 目标变量 | `Churn`（`Yes` 共 1,869 条，占 26.54%） |
| 使用的特征 | 3 个数值特征（`tenure`、`MonthlyCharges`、`TotalCharges`）+ 16 个类别特征 |
| 不进入特征 | `customerID`（仅作业务关联键）、`Churn`（标签） |
| 清洗 | `TotalCharges` 中 11 个空值全部来自 `tenure == 0` 客户；转数值后填 0 |
| 划分 | 分层 80/20，`random_state=42` → 训练 5,634（1,495 流失）、测试 1,409（374 流失） |

原始 CSV **不在本仓库分发**，因为其再分发条款无法核实；获取与放置步骤见
[data/README.md](data/README.md)。

## 方法

```text
EDA（01）→ 预处理 Pipeline（02）→ LR / DT / RF + 分层 CV（03）
        → 模型解释（RF MDI + 五折置换重要性）
        → OOF 风险排序（04）→ Top-K 业务指标 → SQLite 分群
```

- **防泄漏。** 所有变换都放在 scikit-learn `Pipeline` 内，标准化与独热编码只在每一折的
  训练部分拟合，绝不在验证折或测试集上拟合。
- **为什么排除 `customerID`。** 它是随机标识符，没有业务信号，保留会让模型记住行。
- **为什么树模型不标准化。** 数值标准化只影响逻辑回归的系数尺度；树的分裂对单调变换
  不变，因此树流水线对数值列直接 passthrough。
- **模型配置（与既有实验保持一致）。**
  - 逻辑回归：L2、`C=1`、`max_iter=1000`。
  - 决策树：`GridSearchCV`，`max_depth ∈ {3,4,5,6,None}`、
    `min_samples_split ∈ {2,10,50}`、`min_samples_leaf ∈ {1,10,50,100}`；最优
    `max_depth=6, min_samples_split=2, min_samples_leaf=100`。
  - 随机森林：`GridSearchCV`，`n_estimators ∈ {100,300}`、`max_features ∈ {sqrt,0.5}`、
    `max_depth ∈ {5,8,None}`、`min_samples_split ∈ {2,10}`、
    `min_samples_leaf ∈ {1,20,100}`；最优 `n_estimators=300, max_features=sqrt,
    max_depth=None, min_samples_split=2, min_samples_leaf=20`，`bootstrap=True`。
- **验证协议。** 训练集上使用 `StratifiedKFold(n_splits=5, shuffle=True,
  random_state=42)` 完成 CV、网格搜索、OOF 预测与置换重要性。超参数在同一套 CV 上选择，
  这是已知的轻度乐观偏差来源（没有做嵌套 CV）。
- **排序规则。** OOF 概率按 `ChurnProbability` 降序、`customerID` 升序打破并列；
  `RiskRank` 从 1 开始。

## 模型评估

![ROC 对比](outputs/figures/roc_comparison.png)

![Precision-Recall 对比](outputs/figures/pr_comparison.png)

下表来自本次重跑结果
[`outputs/tables/model_evaluation.csv`](outputs/tables/model_evaluation.csv)
（CV = 5,634 名训练客户上的五折均值；Test = 1,409 名客户的一次性分层留出集，未参与拟合
或选择）。

| 模型 | CV ROC-AUC | Test ROC-AUC | Test Average Precision | Test Accuracy | Test Precision | Test Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | 0.8461 ± 0.0126 | 0.8420 | 0.6337 | 0.8055 | 0.6572 | 0.5588 |
| 决策树 | 0.8327 ± 0.0103 | 0.8353 | 0.6317 | 0.7984 | 0.6667 | 0.4813 |
| 随机森林 | 0.8478 ± 0.0091 | 0.8443 | 0.6506 | 0.8048 | 0.6840 | 0.4920 |

随机森林的 OOB ROC-AUC 为 0.8479（袋外准确率 0.8039）。

- 三个模型的差异很小：LR 与 RF 的 CV 差距为 0.0017 ROC-AUC，远小于折间标准差（约 0.01）。
- **默认阈值指标与排序指标回答的是不同问题。** 在 0.5 阈值下决策树的 precision 最高但
  recall 最低，而它的整体排序质量（AUC/AP）是三者中最弱的；因此本文分别报告与阈值无关的
  指标和 Top-K 指标。
- **Champion：逻辑回归；Challenger：随机森林。** 两者整体排序几乎持平，RF 的 Top-K 优势
  不稳定（K=200、1,500 更好，K=50/100/1,000/2,000 更差，K=500 相同），而 LR 更简单、
  更易向业务方解释、预处理负担最小。这是**可维护性判断，不是统计显著性结论** —— 没有做
  显著性检验，也没有测量部署耗时。

## 业务评估

[`outputs/tables/business_model_comparison.csv`](outputs/tables/business_model_comparison.csv)
在多个联系容量下比较两个候选模型的 OOF 表现。

| K | 联系比例 | LR 命中流失客户 | RF 命中流失客户 | LR Precision@K | LR Recall@K | LR Lift@K |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.9% | 46 | 44 | 0.920 | 0.031 | 3.47 |
| 100 | 1.8% | 89 | 87 | 0.890 | 0.060 | 3.35 |
| 200 | 3.5% | 165 | 174 | 0.825 | 0.110 | 3.11 |
| 500 | 8.9% | 381 | 381 | 0.762 | 0.255 | 2.87 |
| 1,000 | 17.7% | 696 | 690 | 0.696 | 0.466 | 2.62 |
| 1,500 | 26.6% | 924 | 929 | 0.616 | 0.618 | 2.32 |
| 2,000 | 35.5% | 1,112 | 1,109 | 0.556 | 0.744 | 2.10 |

![累计增益](outputs/figures/gains_comparison.png)

![累计 Lift](outputs/figures/lift_comparison.png)

指标定义（N = 5,634，P = 1,495）：`Precision@K = TP/K`、`Recall@K = TP/P`、
`Lift@K = Precision@K / (P/N)`。Gains 曲线从 (0,0) 到 (1,1)，recall 单调非减；Lift 只在
K ≥ 1 时定义，终点为 1。

**Lift 是流失客户数量的相对倍数，不是留存率或利润效应。** Lift@100 = 3.35 表示 100 人的
名单里的真实流失客户数约为随机抽取 100 人的 3.35 倍 —— 它并不说明联系后有多少人会留下。

## 关键发现与建议

![按合同类型观察流失率](outputs/figures/churn_by_contract.png)

![按在网时长分组观察流失率](outputs/figures/churn_by_tenure.png)

![置换重要性](outputs/figures/permutation_importance.png)

![分群热力图](outputs/figures/segment_churn_heatmap.png)

*前两张图基于完整的 7,043 名客户数据；下文引用的分群数字来自风险排序所覆盖的 5,634 名训练
客户（`outputs/tables/sql_*.csv`），因此两者的比率会有微小差异。*

**1. 合同类型主导观察流失率。** 月度合同客户流失率 42.7%，一年合同 11.1%，两年合同 2.9%
—— 相差约 15 倍（[`sql_contract_summary.csv`](outputs/tables/sql_contract_summary.csv)）。

**2. 新客户流失最多。** 训练集中，0–12 个月客户流失率 47.3%，49 个月以上客户 9.9%；
0–12 个月分群占用了 500 个联系名额中的 410 个（预算的 82%），其群体内联系率 23.6%
（[`sql_tenure_summary.csv`](outputs/tables/sql_tenure_summary.csv)）。

**3. 两个效应叠加。** 月度合同 × 0–12 个月分群有 1,594 名客户、观察流失率 51.1%，并包含
全部流失客户的 54.4%；该分群内部联系率 25.7%，而其余分群几乎没有获得名额
（[`customer_segment_summary.csv`](outputs/tables/customer_segment_summary.csv)）。两年
合同 × 0–12 个月分群观察流失率为 0%（55 人）—— 提醒小分群本身噪声很大。

**4. 模型驱动因素与描述性结论一致。** 随机森林的置换重要性（按 ROC-AUC 下降排序）依次为
`Contract`（0.0396）、`tenure`（0.0202）、`InternetService`（0.0181）、
`TotalCharges`（0.0098）、`OnlineSecurity`（0.0050）；误差线是五折重要性的标准差。

**建议（风险监测与实验设计，不是效果保证）：**

- 联系容量紧张时，优先覆盖在网时间短的月度合同客户；排序在 K ≤ 200 时增益最大，
  precision 高于 0.82。
- 把入网 12 个月视为挽留关键窗口，设计结构化的新人关怀/回访机制，并用随机对照留出组
  衡量效果，而不是用排序分数代替效果。
- 先做小规模联系容量实验（例如 100 vs 500）并设对照组，估计真实挽留提升后再扩量，因为
  现有指标只衡量识别能力。
- 在新人群上监控概率校准与数据漂移；本项目的分群平均风险接近观察流失率，但那只是描述性
  检查，不构成校准保证。

## 局限与后续工作

- 这是**静态历史数据的分类与排序项目**，不是生产部署，也不是经过验证的未来时点预测；
  没有做时间外验证。
- **OOF 分数并不完全干净。** 每个 OOF 预测都来自没见过该客户的折模型，但 RF 超参数是在
  同一训练 CV 上选择的，因此探索性的 OOF 比较仍带有模型选择乐观偏差；没有做嵌套 CV。
- **测试集在教学迭代中已被查看过。** 测试指标是既有留出集的描述性结果，不是此后所有建模
  决策之前完全未接触的最终验证。
- **随机森林置换重要性衡量预测贡献**，会受相关特征影响，**不证明因果**，也不能直接与 LR
  系数比较。
- **高风险不等于高干预收益。** 缺少干预实验、活动成本、未来利润或 CLV，无法估计实际挽留
  成功率、因果效应或 ROI。`TotalCharges` 是历史累计消费，不等于未来价值。
- 未测量部署成本、推理延迟或维护成本，也没有做统计检验来比较 LR 与 RF。
- 分群层面的平均预测风险接近观察流失率，只是探索性诊断，不是整体校准良好的证据。
- **后续工作：** 用更晚的队列做时间外验证、带成本数据的随机联系实验、校准曲线，以及用
  嵌套 CV 得到完全无偏的模型比较。

## 仓库结构与复现

```text
telco-churn-ml/
├── data/
│   ├── README.md                     # 原始 CSV 获取方式（不分发）
│   └── Telco-Customer-Churn.csv      # 仅本地存在，已被 git 忽略
├── notebooks/
│   ├── 01_eda.ipynb                  # EDA + 按合同/在网时长的流失率图
│   ├── 02_preprocessing.ipynb        # 清洗、划分、标准化/独热、Pipeline
│   ├── 03_modeling.ipynb             # LR/DT/RF、CV、网格搜索、PI、ROC/PR、汇总表
│   └── 04_business_analysis.ipynb    # OOF 排序、Top-K、gains/lift、SQLite + SQL
├── src/telco_churn/
│   ├── config.py                     # 特征列表、标签、随机种子
│   ├── data.py                       # 读取、TotalCharges 清洗、划分
│   ├── preprocessing.py              # ColumnTransformer（标准化或直通）
│   ├── pipelines.py                  # LR / DT / RF 流水线
│   ├── evaluation.py                 # CV、泛化诊断、测试集指标
│   ├── interpretation.py             # 五折置换重要性
│   ├── ranking.py                    # 风险排序（确定性并列规则）
│   └── business_metrics.py           # Top-K 与累计业务指标
├── tests/                            # pytest（单元 + SQLite + 真实数据回归）
├── outputs/
│   ├── figures/                      # 8 张导出 PNG（300 dpi）
│   ├── tables/                       # 8 张汇总 CSV
│   └── telco_business.sqlite         # 可重建的本地库，已被 git 忽略
├── docs/
│   ├── project_presentation.md       # 三分钟面试讲稿（中英）与问答
│   └── delivery_acceptance_report.md # 验收证据
├── pyproject.toml
└── requirements-lock.txt
```

**环境。** 在 Windows 11、Python **3.12.4**（conda base 与干净 `venv` 各验证一次）、
pandas 2.2.2、scikit-learn 1.4.2、numpy 1.26.4、matplotlib 3.8.4 下验证通过。SQLite 使用
标准库 `sqlite3`，不需要安装数据库服务器。

```powershell
# 1) 环境与安装（在仓库根目录）
python --version                       # 3.12.4
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m pip check
python -c "import telco_churn; print(telco_churn.__file__)"
```

**数据放置。** 把 `Telco-Customer-Churn.csv` 放到 `data/`（见
[data/README.md](data/README.md)）；Notebook 以自身所在目录为工作目录，读取
`../data/Telco-Customer-Churn.csv`。

**运行 Notebook。** 在 `notebooks/` 目录下依次执行，每个 Notebook 使用全新 Kernel。
各 Notebook 会自动创建 `../outputs/figures/` 与 `../outputs/tables/`，04 还会写入
`../outputs/telco_business.sqlite`。

```powershell
cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 01_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 02_preprocessing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 03_modeling.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 04_business_analysis.ipynb
```

在 Jupyter/VS Code 中请选择已安装本包的 Python Kernel，并确认工作目录为 `notebooks/`。
`03_modeling.ipynb` 是最慢的一步（360 次随机森林网格拟合 + 五折置换重要性，笔记本上约
1–2 分钟）；04 直接复用已选定的 RF 超参数，不重复网格搜索。

**运行测试**（在仓库根目录）：

```powershell
python -m pytest tests -v
```

需要原始数据或已生成产物的测试，在文件缺失时会自动跳过。

**产物。** 图表：`outputs/figures/*.png`。汇总表：`outputs/tables/*.csv`
（`model_evaluation`、`permutation_importance`、`business_model_comparison`、
`contract_summary`、`tenure_summary`、`customer_segment_summary`、
`sql_contract_summary`、`sql_tenure_summary`）。SQLite 数据库仅本地保存并已被忽略；
删除后重跑 04 即可重建。

## 数据归属与许可

- 数据集：IBM 示例数据 "Telco Customer Churn"（常见分发渠道为 Kaggle，
  `blastchar/telco-customer-churn`）。数据出版方记为 IBM。
- **许可状态：未核实。** 未能确认明确的分发许可，因此原始 CSV 未提交，也不主张任何商用
  权利。请自行按上面的链接获取数据。
- **代码许可：未添加。** 本仓库暂未附开源许可；选择许可是仓库所有者的决定，在此之前适用
  默认版权。
- 除数据集本身合成的 `customerID` 外，未使用可识别个人身份的信息，也未导出任何客户级风险
  名单。
