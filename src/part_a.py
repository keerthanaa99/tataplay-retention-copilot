"""Part A: Data Foundation — Audit, Clean, Store, Query.

Reads raw exports from data/raw/, audits data quality, produces cleaned CSVs
in data/clean/ (without imputing missing values), stores tables in
data/tataplay.db, and executes the four analytical queries in sql/queries.sql.
"""

from pathlib import Path
import re
import shutil
import sqlite3

import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
DB_PATH = Path("data/tataplay.db")
SQL_PATH = Path("sql/queries.sql")

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "chennai": "Chennai",
    "madras": "Chennai",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def audit_dataframe(name: str, df: pd.DataFrame) -> None:
    """Print shape, column dtypes, and missing counts/percentages."""
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        }
    )
    print(summary.to_string())


def audit_raw(subs_raw: pd.DataFrame, rech_raw: pd.DataFrame) -> None:
    """Audit raw subscribers and recharges tables and print reference counts."""
    audit_dataframe("raw/subscribers.csv", subs_raw)
    subs_dups = int(subs_raw.duplicated().sum())
    subs_distinct_ids = int(subs_raw["subscriber_id"].nunique())
    blank_age = int(subs_raw["age"].isna().sum())
    age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    age_out_range = int(((age_num < 10) | (age_num > 100)).sum())
    blank_payment = int(subs_raw["payment_mode"].isna().sum())
    raw_city_spellings = int(subs_raw["city"].nunique(dropna=True))
    raw_auto_spellings = int(subs_raw["auto_renew"].nunique(dropna=True))
    blank_next_cycle = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

    print("\nSubscribers Raw Summary:")
    print(f"  rows={len(subs_raw)}, exact_duplicates={subs_dups}, distinct_subscriber_id={subs_distinct_ids}")
    print(f"  blank_age={blank_age}, age_outside_10_100={age_out_range}, blank_payment_mode={blank_payment}")
    print(f"  distinct_raw_city_spellings={raw_city_spellings}, distinct_raw_auto_renew_spellings={raw_auto_spellings}")
    print(f"  blank_next_cycle_recharge_inr={blank_next_cycle}")

    audit_dataframe("raw/recharges.csv", rech_raw)
    rech_dups = int(rech_raw.duplicated().sum())
    rech_distinct_ids = int(rech_raw["recharge_id"].nunique())
    amt_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    non_numeric_amts = int(amt_num.isna().sum())
    raw_status_spellings = int(rech_raw["status"].nunique(dropna=True))
    orphan_rows = int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum())

    print("\nRecharges Raw Summary:")
    print(f"  rows={len(rech_raw)}, exact_duplicates={rech_dups}, distinct_recharge_id={rech_distinct_ids}")
    print(f"  non_plain_number_amounts={non_numeric_amts}, distinct_raw_status_spellings={raw_status_spellings}")
    print(f"  orphan_subscriber_rows={orphan_rows}")


def clean_subscribers(subs_raw: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate and standardize subscribers without imputing missing values."""
    df = subs_raw.copy()
    before_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed_dups = before_rows - len(df)

    raw_city = df["city"].copy()
    df["city"] = df["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    if df["city"].isna().any():
        raise ValueError("Unmapped city value found after standardization.")
    city_changed = int((raw_city != df["city"]).sum())

    raw_auto = df["auto_renew"].copy()
    df["auto_renew"] = df["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)
    if df["auto_renew"].isna().any():
        raise ValueError("Unmapped auto_renew value found after standardization.")
    auto_changed = int((raw_auto != df["auto_renew"]).sum())

    age_num = pd.to_numeric(df["age"], errors="coerce")
    invalid_age_mask = (age_num < 10) | (age_num > 100)
    invalid_ages_nulled = int(invalid_age_mask.sum())
    df["age"] = age_num.mask(invalid_age_mask).astype("Int64")

    print("\n=== CLEAN: subscribers ===")
    print(f"  removed_exact_duplicates={removed_dups}, remaining_rows={len(df)}")
    print(f"  city_values_standardized={city_changed}, auto_renew_values_standardized={auto_changed}")
    print(f"  impossible_ages_set_to_missing={invalid_ages_nulled}")
    print("  city_counts:", df["city"].value_counts().to_dict())
    print("  auto_renew_counts:", df["auto_renew"].value_counts().to_dict())
    print(f"  remaining_missing_age={int(df['age'].isna().sum())}, remaining_missing_payment_mode={int(df['payment_mode'].isna().sum())}")
    churned_count = int(df["churned"].sum())
    print(f"  churned_subscribers={churned_count} ({churned_count / len(df) * 100:.2f}%)")
    return df


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate recharges, remove orphans, normalize status, rebuild text amounts, parse dates."""
    df = rech_raw.copy()
    before_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed_dups = before_rows - len(df)

    valid_subs = set(subs_clean["subscriber_id"])
    orphan_mask = ~df["subscriber_id"].isin(valid_subs)
    removed_orphans = int(orphan_mask.sum())
    df = df.loc[~orphan_mask].reset_index(drop=True)

    raw_status = df["status"].copy()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    status_changed = int((raw_status != df["status"]).sum())

    amt_num = pd.to_numeric(df["amount_inr"], errors="coerce")
    rebuild_mask = amt_num.isna()
    amounts_rebuilt = int(rebuild_mask.sum())
    sub_monthly = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    df["amount_inr"] = amt_num.fillna(df["subscriber_id"].map(sub_monthly)).astype("int64")

    df["recharge_date"] = pd.to_datetime(df["recharge_date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")

    succ_total = int(df.loc[df["status"] == "success", "amount_inr"].sum())
    print("\n=== CLEAN: recharges ===")
    print(f"  removed_exact_duplicates={removed_dups}, removed_orphan_rows={removed_orphans}, remaining_rows={len(df)}")
    print(f"  status_values_lowercased={status_changed}, amounts_rebuilt={amounts_rebuilt}")
    print("  status_counts:", df["status"].value_counts().to_dict())
    print(f"  total_successful_recharge_amount_inr={succ_total}")
    return df


def parse_sql_queries(sql_text: str) -> dict[str, str]:
    """Split sql/queries.sql into named Q1..Q4 statements."""
    pattern = re.compile(r"^--\s*(Q\d+):.*$", re.MULTILINE)
    matches = list(pattern.finditer(sql_text))
    queries: dict[str, str] = {}
    for idx, m in enumerate(matches):
        name = m.group(1)
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sql_text)
        queries[name] = sql_text[start:end].strip()
    return queries


def store_and_query(
    subs_clean: pd.DataFrame,
    rech_clean: pd.DataFrame,
    plans_df: pd.DataFrame,
) -> None:
    """Write cleaned tables to SQLite and execute Q1-Q4 from sql/queries.sql."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        subs_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech_clean.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_df.to_sql("plans", conn, if_exists="replace", index=False)

        queries = parse_sql_queries(SQL_PATH.read_text(encoding="utf-8"))

        print("\n=== SQL Q1: Revenue by plan ===")
        q1 = pd.read_sql_query(queries["Q1"], conn)
        print(q1.to_string(index=False))

        # Confirm one row of Q1 with pandas groupby
        merged = (
            rech_clean.loc[rech_clean["status"] == "success"]
            .merge(subs_clean[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
            .merge(plans_df[["plan_id", "plan_name"]], on="plan_id", how="inner")
        )
        pd_q1 = (
            merged.groupby("plan_name", as_index=False)
            .agg(
                total_revenue_inr=("amount_inr", "sum"),
                avg_amount_inr=("amount_inr", lambda s: round(s.mean(), 2)),
                distinct_subscribers=("subscriber_id", "nunique"),
            )
            .sort_values("total_revenue_inr", ascending=False)
        )
        top_plan = pd_q1.iloc[0]
        print(
            f"  [pandas groupby check - {top_plan['plan_name']}] "
            f"sum={int(top_plan['total_revenue_inr'])}, avg={top_plan['avg_amount_inr']:.2f}, "
            f"subscribers={int(top_plan['distinct_subscribers'])}"
        )

        print("\n=== SQL Q2: Subscribers who never successfully recharged ===")
        q2 = pd.read_sql_query(queries["Q2"], conn)
        tenure_zero = int((q2["tenure_months"] == 0).sum())
        print(f"  total_subscribers={len(q2)}, tenure_months_0={tenure_zero}")

        print("\n=== SQL Q3: City spend ranking ===")
        q3 = pd.read_sql_query(queries["Q3"], conn)
        rank1_counts = q3.loc[q3["spend_rank"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        row1_counts = q3.loc[q3["spend_row_number"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        print("  rank_1_counts_per_city:", rank1_counts)
        print("  row_number_1_counts_per_city:", row1_counts)
        print("  Kolkata first 4 rows:")
        print(q3.loc[q3["city"] == "Kolkata"].head(4).to_string(index=False))

        print("\n=== SQL Q4: Running total for TP00010 ===")
        q4 = pd.read_sql_query(queries["Q4"], conn)
        print(q4.to_string(index=False))
        print(f"  rows={len(q4)}, final_running_total={int(q4['running_total_inr'].iloc[-1])}")


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    subs_raw = pd.read_csv(RAW_DIR / "subscribers.csv")
    rech_raw = pd.read_csv(RAW_DIR / "recharges.csv")
    plans_df = pd.read_csv(RAW_DIR / "plans.csv")

    audit_raw(subs_raw, rech_raw)
    subs_clean = clean_subscribers(subs_raw)
    rech_clean = clean_recharges(rech_raw, subs_clean)

    subs_clean.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech_clean.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    shutil.copyfile(RAW_DIR / "plans.csv", CLEAN_DIR / "plans.csv")

    store_and_query(subs_clean, rech_clean, plans_df)


if __name__ == "__main__":
    main()
