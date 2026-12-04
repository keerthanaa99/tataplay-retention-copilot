"""Shared feature engineering for Tata Play churn scoring (used by Part B and copilot.py)."""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

LEAKAGE_NUMERIC_FEATURES = ["next_cycle_recharge_inr"]
LEAKAGE_CATEGORICAL_FEATURES = ["closure_request_logged"]


def attach_recharge_features(subs: pd.DataFrame, rech: pd.DataFrame) -> pd.DataFrame:
    """Compute n_success_6m, n_failed_6m, and recency_days as of 2026-03-31 and join to subscribers."""
    subs_clean = subs.replace({None: np.nan}).copy()
    rech_clean = rech.copy()
    rech_clean["recharge_date"] = pd.to_datetime(rech_clean["recharge_date"], format="%Y-%m-%d")

    rech_window = rech_clean.loc[rech_clean["recharge_date"] <= SNAPSHOT_DATE]

    success_agg = (
        rech_window.loc[rech_window["status"] == "success"]
        .groupby("subscriber_id")
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success_date=("recharge_date", "max"),
        )
    )
    failed_agg = (
        rech_window.loc[rech_window["status"] == "failed"]
        .groupby("subscriber_id")
        .agg(n_failed_6m=("recharge_id", "count"))
    )

    df = subs_clean.merge(success_agg, on="subscriber_id", how="left")
    df = df.merge(failed_agg, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype("int64")
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype("int64")
    df["recency_days"] = (SNAPSHOT_DATE - df["last_success_date"]).dt.days
    return df.drop(columns=["last_success_date"])


def build_modelling_table(
    subs_path: str | Path = "data/clean/subscribers.csv",
    rech_path: str | Path = "data/clean/recharges.csv",
) -> pd.DataFrame:
    """Load clean CSV tables and return the Part B modelling table."""
    subs = pd.read_csv(subs_path)
    rech = pd.read_csv(rech_path)
    return attach_recharge_features(subs, rech)


def build_subscriber_features_from_db(
    conn: sqlite3.Connection,
    subscriber_id: str,
) -> pd.DataFrame:
    """Query one subscriber and their recharges from SQLite and build Part B feature columns."""
    sub_df = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    if sub_df.empty:
        raise KeyError(f"Subscriber {subscriber_id} not found in database.")
    rech_df = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    return attach_recharge_features(sub_df, rech_df)

