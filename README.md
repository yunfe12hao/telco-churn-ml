# Telco Customer Churn — Prediction and Retention Prioritization

English | [简体中文](README.zh-CN.md)

A churn-risk ranking project on the IBM Telco Customer Churn dataset (7,043 customers,
26.5% churned). Three classifiers are compared under one stratified 5-fold protocol,
and the champion model's out-of-fold scores are turned into a ranked contact list for a
capacity-constrained retention team, then cross-tabulated with SQL.

## Executive summary

- **Ranking quality.** Logistic Regression reaches a **5-fold CV ROC-AUC of 0.8461** on
  the training cohort and **0.8420 on the held-out test set** (Average Precision 0.6337
  against a 26.5% positive rate).
- **Small-contact-list performance.** With **K = 100** (1.8% of the training cohort) the
  OOF list contains **89 of 1,495 churners** — Precision@100 **0.89**, Lift@100 **3.35**.
- **Capacity trade-off.** At **K = 2,000** (35.5% of the cohort) the same ranking still
  captures **1,112 churners**, i.e. **74.4% recall** at Lift@2000 **2.10**.
- **Where the risk sits.** In the training cohort, **51.1%** of month-to-month customers
  in their first 12 months churned (1,594 customers, 814 churners) — **54.4% of all
  churners** sit in that one segment, and all of the Top-500 list comes from
  month-to-month contracts.

> All business figures are **identification** results on the training cohort (OOF
> predictions). They quantify how many real churners a contact list contains, not how
> many customers a campaign would retain.

## Business Problem

The retention team can contact only a small share of the base each month, while the
observed churn rate is 26.5%. Two questions follow:

1. Can churn be ranked well enough that a short list concentrates far more churners than
   random selection?
2. If so, which segments should receive the limited contact capacity?

**K = 500** is used throughout as an illustrative monthly contact capacity (8.9% of the
training cohort). It is a scenario parameter, **not** an optimised or recommended value.
The deliverable is a risk-ranking and segmentation view; whether an intervention actually
retains a customer is outside the scope of this project (see *Limitations*).

## Dataset

| Item | Value |
| --- | --- |
| Source | IBM sample data "Telco Customer Churn", mirrored on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Raw shape | 7,043 rows × 21 columns |
| Target | `Churn` (`Yes` = 1,869 records, 26.54%) |
| Features used | 3 numeric (`tenure`, `MonthlyCharges`, `TotalCharges`), 16 categorical |
| Excluded from features | `customerID` (business key only), `Churn` (label) |
| Cleaning | 11 blank `TotalCharges` values are all from `tenure == 0` customers; converted to numeric and filled with `0` |
| Split | Stratified 80/20, `random_state=42` → train 5,634 (1,495 churners), test 1,409 (374 churners) |

The raw CSV is **not** redistributed here because its redistribution terms could not be
verified; see [data/README.md](data/README.md) for the exact download and placement
steps.

## Methodology

```text
EDA (01)  →  preprocessing Pipeline (02)  →  LR / DT / RF with stratified CV (03)
          →  interpretation (RF MDI + 5-fold permutation importance)
          →  OOF risk ranking (04)  →  Top-K business metrics  →  SQLite segmentation
```

- **Leakage control.** Every transform lives inside a scikit-learn `Pipeline`, so scaling
  and one-hot encoding are fitted on the fold's training part only, never on validation
  data or the test set.
- **Why `customerID` is excluded.** It is a random identifier with no business signal, and
  keeping it would let a model memorise rows.
- **Why trees are not standardised.** Numeric standardisation only affects the logistic
  regression's coefficients; tree splits are invariant to monotone transforms, so the tree
  pipelines pass numeric columns through unchanged.
- **Model configurations (unchanged from the earlier experiments).**
  - Logistic Regression: L2, `C=1`, `max_iter=1000`.
  - Decision Tree: `GridSearchCV` over `max_depth ∈ {3,4,5,6,None}`,
    `min_samples_split ∈ {2,10,50}`, `min_samples_leaf ∈ {1,10,50,100}`; best
    `max_depth=6, min_samples_split=2, min_samples_leaf=100`.
  - Random Forest: `GridSearchCV` over `n_estimators ∈ {100,300}`,
    `max_features ∈ {sqrt,0.5}`, `max_depth ∈ {5,8,None}`,
    `min_samples_split ∈ {2,10}`, `min_samples_leaf ∈ {1,20,100}`; best
    `n_estimators=300, max_features=sqrt, max_depth=None, min_samples_split=2,
    min_samples_leaf=20`, `bootstrap=True`.
- **Validation protocol.** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on
  the training cohort for CV, grid search, OOF predictions and permutation importance.
  Hyperparameters were selected on this same CV, which is a known source of mild optimism
  (no nested CV was run).
- **Ranking rule.** OOF probabilities are sorted by `ChurnProbability` descending and
  `customerID` ascending to break ties; `RiskRank` starts at 1.

## Model Evaluation

![ROC comparison](outputs/figures/roc_comparison.png)

![Precision-Recall comparison](outputs/figures/pr_comparison.png)

Metrics below come from the rerun recorded in
[`outputs/tables/model_evaluation.csv`](outputs/tables/model_evaluation.csv)
(CV = 5-fold mean on the 5,634 training customers; Test = one stratified 1,409-customer
hold-out, never used for fitting or selection).

| Model | CV ROC-AUC | Test ROC-AUC | Test Average Precision | Test Accuracy | Test Precision | Test Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8461 ± 0.0126 | 0.8420 | 0.6337 | 0.8055 | 0.6572 | 0.5588 |
| Decision Tree | 0.8327 ± 0.0103 | 0.8353 | 0.6317 | 0.7984 | 0.6667 | 0.4813 |
| Random Forest | 0.8478 ± 0.0091 | 0.8443 | 0.6506 | 0.8048 | 0.6840 | 0.4920 |

Random Forest OOB ROC-AUC is 0.8479 (out-of-bag accuracy 0.8039).

- Differences between the three models are small: the CV gap between LR and RF is 0.0017
  ROC-AUC, far smaller than the fold-to-fold standard deviation (~0.01).
- **Default-threshold metrics and ranking metrics answer different questions.** At the
  0.5 threshold the decision tree has the highest precision but the lowest recall, while
  its ranking quality (AUC/AP) is the weakest of the three; threshold-free and Top-K views
  are reported separately for exactly that reason.
- **Champion: Logistic Regression; Challenger: Random Forest.** The two are almost tied on
  global ranking, RF's Top-K advantage is unstable (better at K=200 and K=1,500, worse at
  K=50/100/1,000/2,000, identical at K=500), and LR is simpler, faster to explain to
  business stakeholders, and has the smallest preprocessing footprint. This is a
  maintainability judgement, **not** a claim of statistical superiority — no significance
  test was run and no deployment latency was measured.

## Business Evaluation

[`outputs/tables/business_model_comparison.csv`](outputs/tables/business_model_comparison.csv)
compares both candidate models on OOF scores at several contact capacities.

| K | Contact rate | LR churners found | RF churners found | LR Precision@K | LR Recall@K | LR Lift@K |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.9% | 46 | 44 | 0.920 | 0.031 | 3.47 |
| 100 | 1.8% | 89 | 87 | 0.890 | 0.060 | 3.35 |
| 200 | 3.5% | 165 | 174 | 0.825 | 0.110 | 3.11 |
| 500 | 8.9% | 381 | 381 | 0.762 | 0.255 | 2.87 |
| 1,000 | 17.7% | 696 | 690 | 0.696 | 0.466 | 2.62 |
| 1,500 | 26.6% | 924 | 929 | 0.616 | 0.618 | 2.32 |
| 2,000 | 35.5% | 1,112 | 1,109 | 0.556 | 0.744 | 2.10 |

![Cumulative gains](outputs/figures/gains_comparison.png)

![Cumulative lift](outputs/figures/lift_comparison.png)

Metric definitions (N = 5,634, P = 1,495): `Precision@K = TP/K`, `Recall@K = TP/P`,
`Lift@K = Precision@K / (P/N)`. Gains start at (0,0) and end at (1,1); recall is
non-decreasing; lift is defined only for K ≥ 1 and ends at 1.

**Lift is a relative count of churners, not a retention or profit effect.** Lift@100 = 3.35
means a 100-customer list contains about 3.35× as many real churners as 100 randomly
chosen customers would — it says nothing about how many of them would stay if contacted.

## Key Insights & Recommendations

![Churn by contract](outputs/figures/churn_by_contract.png)

![Churn by tenure group](outputs/figures/churn_by_tenure.png)

![Permutation importance](outputs/figures/permutation_importance.png)

![Segment heatmap](outputs/figures/segment_churn_heatmap.png)

*The first two figures describe the full 7,043-customer dataset; the segment numbers
quoted below are computed on the 5,634-customer training cohort that the risk ranking
covers (`outputs/tables/sql_*.csv`), which is why their rates differ slightly.*

**1. Contract type dominates the observed churn rate.** 42.7% of month-to-month customers
churned versus 11.1% (one year) and 2.9% (two year) — a 15× spread
([`sql_contract_summary.csv`](outputs/tables/sql_contract_summary.csv)).

**2. New customers churn most.** Within the training cohort, 47.3% of 0–12-month customers
churned versus 9.9% of 49+-month customers; the 0–12-month group consumes 410 of the 500
contact slots (82% of the budget) at a 23.6% contact rate
([`sql_tenure_summary.csv`](outputs/tables/sql_tenure_summary.csv)).

**3. The two effects compound.** The month-to-month × 0–12-month segment holds 1,594
customers with a 51.1% observed churn rate and 54.4% of all churners; contact rate inside
that segment is 25.7%, while every other segment receives almost nothing
([`customer_segment_summary.csv`](outputs/tables/customer_segment_summary.csv)). Two-year
customers in their first 12 months show 0% observed churn (55 customers) — a reminder that
small segments are noisy.

**4. Model drivers agree with the descriptive view.** Permutation importance on the RF
(highest ROC-AUC drop first) ranks `Contract` (0.0396), `tenure` (0.0202),
`InternetService` (0.0181), `TotalCharges` (0.0098) and `OnlineSecurity` (0.0050); the
error bars are the SD of the five fold-level importances.

**Recommendations (risk monitoring and experimentation, not guarantees):**

- Prioritise month-to-month customers with short tenure when the contact budget is tight;
  the ranking adds the most value at K ≤ 200, where precision is above 0.82.
- Treat the first 12 months as the retention-critical window and design a structured
  onboarding/check-in programme, measured by a randomised hold-out rather than by the
  ranking score.
- Run contact-capacity experiments (e.g. 100 vs 500) with a control group to estimate the
  actual retention uplift before scaling, since the current metrics measure identification
  only.
- Monitor calibration and drift on new cohorts; the segment-level mean risk is close to the
  observed rate here, but that is a descriptive check, not a calibration guarantee.

## Limitations & Next Steps

- This is a **static historical classification and ranking project** — not a production
  deployment and not a validated forecast for future periods. No out-of-time validation was
  performed.
- **OOF scores are not fully clean.** Each OOF prediction comes from a fold model that never
  saw that customer, but the RF hyperparameters were chosen on the same training CV, so the
  exploratory OOF comparison still carries model-selection optimism. No nested CV was run.
- **The test set was inspected during earlier teaching iterations.** Test metrics are
  descriptive results of an existing hold-out; they are not a pristine final validation
  that preceded every modelling decision.
- **RF permutation importance measures predictive contribution**, is affected by correlated
  features, does **not** prove causality, and is not directly comparable to LR coefficients.
- **High risk ≠ high intervention benefit.** Without an intervention experiment, campaign
  costs, future margin or CLV, the project cannot estimate retention success, causal
  effects or ROI. `TotalCharges` is historical cumulative spend, not future value.
- No deployment cost, inference latency or maintenance cost was measured, and no
  statistical test was run to compare LR and RF.
- Group-level mean predicted risk being close to the observed churn rate is an exploratory
  diagnostic, not evidence of global calibration.
- **Next steps:** out-of-time validation on a later cohort, a randomised contact experiment
  with cost data, calibration curves, and nested CV for a fully unbiased model comparison.

## Repository Structure & Reproducibility

```text
telco-churn-ml/
├── data/
│   ├── README.md                     # how to obtain the raw CSV (not redistributed)
│   └── Telco-Customer-Churn.csv      # local only, git-ignored
├── notebooks/
│   ├── 01_eda.ipynb                  # EDA + churn by contract / tenure figures
│   ├── 02_preprocessing.ipynb        # cleaning, split, scaler / one-hot, Pipeline
│   ├── 03_modeling.ipynb             # LR/DT/RF, CV, grid search, PI, ROC/PR, tables
│   └── 04_business_analysis.ipynb    # OOF ranking, Top-K, gains/lift, SQLite + SQL
├── src/telco_churn/
│   ├── config.py                     # feature lists, labels, random seed
│   ├── data.py                       # loading, TotalCharges cleaning, split
│   ├── preprocessing.py              # ColumnTransformer (scale or passthrough)
│   ├── pipelines.py                  # LR / DT / RF pipelines
│   ├── evaluation.py                 # CV, generalisation diagnostics, test metrics
│   ├── interpretation.py             # 5-fold permutation importance
│   ├── ranking.py                    # risk ranking with deterministic tie-break
│   └── business_metrics.py           # Top-K and cumulative business metrics
├── tests/                            # pytest suite (unit + SQLite + real-data regression)
├── outputs/
│   ├── figures/                      # 8 exported PNG figures (300 dpi)
│   ├── tables/                       # 8 exported summary CSVs
│   └── telco_business.sqlite         # rebuildable local DB, git-ignored
├── docs/
│   ├── project_presentation.md       # 3-minute interview script (EN + ZH) and Q&A
│   └── delivery_acceptance_report.md # acceptance evidence
├── pyproject.toml
└── requirements-lock.txt
```

**Environment.** Verified on Windows 11 with Python **3.12.4** (conda base and a clean
`venv`), pandas 2.2.2, scikit-learn 1.4.2, numpy 1.26.4, matplotlib 3.8.4. SQLite is used
through the standard-library `sqlite3` module — no database server is required.

```powershell
# 1) environment + package (from the repository root)
python --version                       # 3.12.4
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m pip check
python -c "import telco_churn; print(telco_churn.__file__)"
```

**Data placement.** Put `Telco-Customer-Churn.csv` in `data/` (see
[data/README.md](data/README.md)); the notebooks read `../data/Telco-Customer-Churn.csv`
relative to their own directory.

**Run the notebooks** in order, each with a fresh kernel, from `notebooks/`. Every
notebook creates `../outputs/figures/` and `../outputs/tables/` if needed, and notebook 04
writes `../outputs/telco_business.sqlite`.

```powershell
cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 01_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 02_preprocessing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 03_modeling.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 04_business_analysis.ipynb
```

In Jupyter/VS Code, select the kernel of the environment where the package was installed
and make sure the working directory is `notebooks/`. `03_modeling.ipynb` is the slow step
(360 RF grid fits plus 5-fold permutation importance, about 1–2 minutes on a laptop);
notebook 04 re-uses the selected RF hyperparameters and does not re-run the grid search.

**Run the tests** from the repository root:

```powershell
python -m pytest tests -v
```

Tests that need the raw dataset or the generated artifacts are skipped automatically when
those files are absent.

**Outputs.** Figures: `outputs/figures/*.png`. Tables: `outputs/tables/*.csv`
(`model_evaluation`, `permutation_importance`, `business_model_comparison`,
`contract_summary`, `tenure_summary`, `customer_segment_summary`,
`sql_contract_summary`, `sql_tenure_summary`). The SQLite database is local-only and
git-ignored; delete it and re-run notebook 04 to rebuild it.

## Data Attribution / License

- Dataset: IBM sample data "Telco Customer Churn" (commonly distributed via Kaggle,
  `blastchar/telco-customer-churn`). Attribution to IBM as the data publisher.
- **License status: not verified.** No explicit redistribution license could be confirmed,
  therefore the raw CSV is not committed and no commercial-use right is claimed. Obtain the
  data yourself from the link above.
- **Code license: none added.** This repository does not carry an open-source license yet;
  choosing one is a decision for the repository owner. Until then, default copyright
  applies.
- No customer-identifiable information beyond the dataset's synthetic `customerID` values
  is used, and no individual-level risk list is exported.
