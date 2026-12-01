"""Integration checks for the three business SQL queries used in notebook 04.

The queries are read straight from ``notebooks/04_business_analysis.ipynb`` so the
test always exercises the statements that are actually shipped, and they are run
against a small synthetic training cohort written to a temporary SQLite file.
"""

import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "04_business_analysis.ipynb"
K = 500  # operational capacity used by the notebook


def load_queries():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    queries = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for match in re.finditer(r'query_(\d)\s*=\s*"""(.*?)"""', source, re.S):
            queries[f"query_{match.group(1)}"] = match.group(2)
    return queries


@pytest.fixture(scope="module")
def queries():
    loaded = load_queries()
    assert set(loaded) == {"query_1", "query_2", "query_3"}
    return loaded


def cohort():
    """900 synthetic training customers with deliberately chosen segment sizes.

    * the cohort is larger than ``K`` so the Top-500 capacity rule is binding;
    * one segment (One year x 0-12 months) holds 40 customers, i.e. below the
      ``HAVING COUNT(*) >= 50`` threshold;
    * two retained segments share a 20% churn rate to exercise ``DENSE_RANK`` ties.
    """
    groups = [
        # (Contract, tenure, customers, churned, avg monthly charges)
        ("Month-to-month", 6, 180, 90, 70.0),
        ("Month-to-month", 18, 165, 33, 75.0),
        ("Month-to-month", 36, 120, 36, 80.0),
        ("One year", 6, 40, 8, 55.0),          # < 50 customers -> removed by HAVING
        ("One year", 36, 205, 41, 65.0),
        ("Two year", 60, 190, 10, 60.0),
    ]
    rows = []
    for contract, tenure, size, churned, charge in groups:
        for i in range(size):
            rows.append(
                {
                    "customerID": f"{len(rows):04d}-SYN{len(rows) % 7}",
                    "Contract": contract,
                    "tenure": tenure,
                    "Churn": "Yes" if i < churned else "No",
                    "MonthlyCharges": charge,
                }
            )
    customers = pd.DataFrame(rows)
    predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "ChurnProbability": np.linspace(0.9, 0.1, len(customers)),
            "RiskRank": np.arange(1, len(customers) + 1),
        }
    )
    return customers, predictions


@pytest.fixture(scope="module")
def connection(tmp_path_factory):
    customers, predictions = cohort()
    db_path = tmp_path_factory.mktemp("db") / "synthetic.sqlite"
    conn = sqlite3.connect(db_path)
    customers.to_sql("customers", conn, if_exists="replace", index=False)
    predictions.to_sql("risk_predictions", conn, if_exists="replace", index=False)
    yield conn, customers, predictions
    conn.close()


def test_tables_have_unique_matching_ids_and_join_does_not_expand(connection):
    conn, customers, predictions = connection
    counts = pd.read_sql_query(
        """
        SELECT 'customers' AS TableName, COUNT(*) AS RowCount FROM customers
        UNION ALL
        SELECT 'risk_predictions', COUNT(*) FROM risk_predictions
        """,
        conn,
    ).set_index("TableName")["RowCount"]

    assert counts["customers"] == counts["risk_predictions"] == 900
    assert len(customers) == len(predictions) == 900

    ids = pd.read_sql_query(
        "SELECT customerID FROM customers INTERSECT SELECT customerID FROM risk_predictions", conn
    )
    assert len(ids) == 900
    assert set(ids["customerID"]) == set(customers["customerID"])
    assert customers["customerID"].is_unique
    assert predictions["customerID"].is_unique

    joined = pd.read_sql_query(
        "SELECT COUNT(*) AS n FROM customers c JOIN risk_predictions r "
        "ON c.customerID = r.customerID",
        conn,
    )
    assert joined["n"].iloc[0] == 900


def test_contract_summary_matches_pandas(connection, queries):
    conn, customers, _ = connection
    sql_df = pd.read_sql_query(queries["query_1"], conn).set_index("Contract")

    expected = customers.groupby("Contract").agg(
        Customers=("customerID", "count"),
        Churned=("Churn", lambda s: int((s == "Yes").sum())),
        ChurnRate=("Churn", lambda s: (s == "Yes").mean()),
        AvgMonthlyCharges=("MonthlyCharges", "mean"),
    )

    assert sql_df.loc[expected.index, "Customers"].tolist() == expected["Customers"].tolist()
    assert sql_df.loc[expected.index, "Churned"].tolist() == expected["Churned"].tolist()
    assert sql_df.loc[expected.index, "ChurnRate"].to_numpy() == pytest.approx(
        expected["ChurnRate"].to_numpy(), abs=5e-5
    )
    assert sql_df.loc[expected.index, "AvgMonthlyCharges"].to_numpy() == pytest.approx(
        expected["AvgMonthlyCharges"].to_numpy(), abs=5e-3
    )
    assert sql_df["Customers"].sum() == 900
    assert sql_df["Churned"].sum() == 218


def test_tenure_allocation_uses_group_size_as_denominator(connection, queries):
    conn, _, _ = connection
    sql_df = pd.read_sql_query(queries["query_2"], conn).set_index("TenureGroup")

    assert list(sql_df.index) == ["0-12 months", "13-24 months", "25-48 months", "49+ months"]
    assert sql_df["Customers"].tolist() == [220, 165, 325, 190]
    assert sql_df["SelectedCustomers"].tolist() == [215, 165, 120, 0]
    assert sql_df["SelectedCustomers"].sum() == K

    for _, row in sql_df.iterrows():
        # The denominator is the segment size, not the 500 contact budget.
        assert row["ContactRate"] == pytest.approx(row["SelectedCustomers"] / row["Customers"], abs=5e-5)
        assert 0.0 <= row["ContactRate"] <= 1.0

    # SUM(...) OVER () must be global, not partitioned by TenureGroup.
    assert sql_df["ContactShare"].sum() == pytest.approx(1.0, abs=2e-3)
    for _, row in sql_df.iterrows():
        assert row["ContactShare"] == pytest.approx(row["SelectedCustomers"] / K, abs=1e-3)


def test_segment_summary_applies_having_and_global_dense_rank(connection, queries):
    conn, customers, predictions = connection
    sql_df = pd.read_sql_query(queries["query_3"], conn)

    tenure_bins = pd.cut(
        customers["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"],
    )
    merged = customers.assign(TenureGroup=tenure_bins).merge(predictions, on="customerID")
    assert len(merged) == 900        # the JOIN does not expand rows

    expected = (
        merged.groupby(["Contract", "TenureGroup"], observed=True)
        .agg(
            Customers=("customerID", "count"),
            Churned=("Churn", lambda s: int((s == "Yes").sum())),
            ChurnRate=("Churn", lambda s: (s == "Yes").mean()),
            SelectedCustomers=("RiskRank", lambda s: int((s <= K).sum())),
        )
        .reset_index()
    )
    expected = expected[expected["Customers"] >= 50]
    # DENSE_RANK is computed on the unrounded churn rate.
    expected["ChurnRateRank"] = (
        expected["ChurnRate"].rank(method="dense", ascending=False).astype(int)
    )
    expected = expected.sort_values(
        ["ChurnRateRank", "Contract", "TenureGroup"]
    ).reset_index(drop=True)

    assert len(sql_df) == len(expected) == 5
    assert sql_df["Contract"].tolist() == expected["Contract"].tolist()
    assert sql_df["TenureGroup"].tolist() == expected["TenureGroup"].tolist()
    assert sql_df["Customers"].tolist() == expected["Customers"].tolist()
    assert sql_df["Churned"].tolist() == expected["Churned"].tolist()
    assert sql_df["ChurnRate"].to_numpy() == pytest.approx(expected["ChurnRate"].to_numpy(), abs=5e-5)
    assert sql_df["ContactRate"].to_numpy() == pytest.approx(
        expected["SelectedCustomers"].to_numpy() / expected["Customers"].to_numpy(), abs=5e-5
    )
    assert sql_df["ChurnRateRank"].tolist() == expected["ChurnRateRank"].tolist()

    # Two retained segments share a 20% churn rate, so DENSE_RANK repeats the rank.
    assert sql_df["ChurnRateRank"].tolist() == [1, 2, 3, 3, 4]

    # The 40-customer segment is removed by HAVING and is absent, not reported as 0%.
    kept = set(zip(sql_df["Contract"], sql_df["TenureGroup"]))
    assert ("One year", "0-12 months") not in kept
    assert sql_df["Customers"].sum() == 860
    assert sql_df["Churned"].sum() == 210
