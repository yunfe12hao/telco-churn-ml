# Data

The project uses the **Telco Customer Churn** dataset published by IBM as a sample
data asset and widely mirrored on Kaggle
(<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>).

## Why the raw CSV is not in this repository

The redistribution terms of the dataset are not documented in a way that can be
verified here, so the raw file (`Telco-Customer-Churn.csv`, 7,043 rows × 21 columns)
is **not** redistributed with this repository. It is ignored by `.gitignore`
(`data/*.csv`).

## How to obtain it

1. Download `Telco-Customer-Churn.csv` from the Kaggle page above (Kaggle account
   required; the dataset is also bundled with several IBM sample-data mirrors).
2. Place the file at exactly this path:

   ```text
   data/Telco-Customer-Churn.csv
   ```

3. Verify the file before running the notebooks:

   ```powershell
   python -c "import pandas as pd; d=pd.read_csv('data/Telco-Customer-Churn.csv'); print(d.shape)"
   # expected: (7043, 21)
   ```

## Schema notes

| Column | Role |
| --- | --- |
| `customerID` | Business key, **not** a model feature |
| `Churn` | Target (`Yes` = churned, 1,869 of 7,043 records) |
| `tenure`, `MonthlyCharges`, `TotalCharges` | Numeric features |
| other 16 columns | Categorical features |

`TotalCharges` is stored as text and contains 11 blank values; all of them belong to
customers with `tenure == 0` and are filled with `0` after conversion to numeric.

## Reference

IBM Sample Data Sets — Telco Customer Churn. Used here for coursework and portfolio
purposes only; no claim is made about commercial reuse rights.
