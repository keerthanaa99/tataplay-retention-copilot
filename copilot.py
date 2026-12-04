"""Part D (Task 5): Retention Copilot combining SQLite, churn model, segments, and RAG."""

import json
from pathlib import Path
import sqlite3
from typing import Literal

import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
import pandas as pd
from pydantic import BaseModel, ValidationError

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_subscriber_features_from_db
from llm_client import call_llm, get_stats, reset_stats
import mock_llm
import policy_rag

DB_PATH = Path("data/tataplay.db")
MODEL_PATH = Path("outputs/churn_model.joblib")
SEGMENTS_PATH = Path("outputs/segments.csv")
PRIORITY_PATH = Path("outputs/retention_priority.csv")
POLICIES_DIR = Path("data/policies")
OUT_PATH = Path("outputs/retention_briefs.jsonl")

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the LLM."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(churn_probability: float) -> Literal["High", "Medium", "Low"]:
    """Map churn probability to High / Medium / Low risk band."""
    if churn_probability >= 0.40:
        return "High"
    if churn_probability >= 0.20:
        return "Medium"
    return "Low"


def expected_policy_action_substring(risk_band: str, tenure_months: int, failed_recharges_6m: int) -> str:
    """Return the key phrase required by retention_offers_policy.txt for verification."""
    if risk_band == "High" and failed_recharges_6m >= 3:
        return "auto-renew setup call"
    if risk_band == "High" and tenure_months >= 12:
        return "15 percent"
    if risk_band == "High":
        return "free add-on pack for 2 months"
    return "No retention offer applies"


def build_brief(
    subscriber_id: str,
    *,
    conn: sqlite3.Connection | None = None,
    model=None,
    segments_map: dict[str, str] | None = None,
    priority_prob_map: dict[str, float] | None = None,
    collection=None,
) -> dict:
    """Assemble subscriber facts from SQLite/models/segments, retrieve policy context, and generate a validated brief."""
    close_conn = False
    if conn is None:
        conn = sqlite3.connect(DB_PATH)
        close_conn = True

    try:
        if model is None:
            model = joblib.load(MODEL_PATH)
        if segments_map is None:
            seg_df = pd.read_csv(SEGMENTS_PATH)
            segments_map = dict(zip(seg_df["subscriber_id"], seg_df["segment_name"]))
        if priority_prob_map is None and PRIORITY_PATH.exists():
            pri_df = pd.read_csv(PRIORITY_PATH)
            priority_prob_map = dict(zip(pri_df["subscriber_id"], pri_df["churn_probability"]))
        if collection is None:
            collection = policy_rag.get_default_collection()

        # (i) Read tenure_months and n_failed_6m from SQLite with SQL as of 2026-03-31
        sql_row = conn.execute(
            """
            SELECT
                s.tenure_months,
                COALESCE(
                    SUM(CASE WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1 ELSE 0 END),
                    0
                ) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            (subscriber_id,),
        ).fetchone()
        if sql_row is None:
            raise KeyError(f"Subscriber {subscriber_id} not found in SQLite database.")
        tenure_months = int(sql_row[0])
        n_failed_6m = int(sql_row[1])

        # Re-score using shared feature builder and saved Part B pipeline
        feat_df = build_subscriber_features_from_db(conn, subscriber_id)
        assert int(feat_df["tenure_months"].iloc[0]) == tenure_months
        assert int(feat_df["n_failed_6m"].iloc[0]) == n_failed_6m
        rescored_prob = float(model.predict_proba(feat_df[MODEL_FEATURES])[:, 1][0])

        # (ii) Compare with saved probability and derive risk band
        if priority_prob_map and subscriber_id in priority_prob_map:
            file_prob = float(priority_prob_map[subscriber_id])
            assert round(file_prob, 4) == round(rescored_prob, 4), (
                f"Probability mismatch for {subscriber_id}: file={file_prob:.6f} vs rescored={rescored_prob:.6f}"
            )
            churn_prob = file_prob
        else:
            churn_prob = rescored_prob
        risk_band = derive_risk_band(churn_prob)

        # (iii) Segment name
        segment_name = segments_map[subscriber_id]

        # (iv) Policy retrieval
        query = (
            f"retention offer for a {risk_band} risk subscriber with "
            f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
        )
        hits = policy_rag.retrieve(query, k=3, collection=collection)
        policy_context = policy_rag.format_context(hits)

        # (v) Prompt construction
        parser = PydanticOutputParser(pydantic_object=RetentionBrief)
        sys_msg = (
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
            + parser.get_format_instructions()
        )
        user_msg = (
            "FACTS:\n"
            f"subscriber_id: {subscriber_id}\n"
            f"risk_band: {risk_band}\n"
            f"tenure_months: {tenure_months}\n"
            f"failed_recharges_6m: {n_failed_6m}\n"
            f"segment: {segment_name}\n\n"
            "POLICY CONTEXT:\n"
            f"{policy_context}"
        )

        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

        # (vi) Parse with up to 2 retries + domain consistency checks
        valid_policy_files = {p.name for p in POLICIES_DIR.glob("*.txt")}
        brief: RetentionBrief | None = None
        last_err: Exception | None = None

        for _ in range(3):
            raw_reply = call_llm(messages)
            try:
                candidate = parser.invoke(raw_reply)
                if candidate.subscriber_id != subscriber_id:
                    raise ValueError(
                        f"subscriber_id mismatch: got {candidate.subscriber_id}, expected {subscriber_id}"
                    )
                if candidate.risk_band != risk_band:
                    raise ValueError(f"risk_band mismatch: got {candidate.risk_band}, expected {risk_band}")
                if candidate.policy_source not in valid_policy_files:
                    raise ValueError(f"Invalid policy_source: {candidate.policy_source}")
                brief = candidate
                break
            except (OutputParserException, ValidationError, ValueError) as exc:
                last_err = exc
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if brief is None:
            raise RuntimeError(f"Failed to generate valid RetentionBrief for {subscriber_id}: {last_err}")

        facts = {
            "subscriber_id": subscriber_id,
            "churn_probability": round(churn_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed_6m,
            "segment": segment_name,
        }
        return {"facts": facts, "brief": brief.model_dump()}
    finally:
        if close_conn:
            conn.close()


def main() -> None:
    priority_df = pd.read_csv(PRIORITY_PATH)
    seg_df = pd.read_csv(SEGMENTS_PATH)
    segments_map = dict(zip(seg_df["subscriber_id"], seg_df["segment_name"]))
    priority_prob_map = dict(zip(priority_df["subscriber_id"], priority_df["churn_probability"]))
    model = joblib.load(MODEL_PATH)
    collection = policy_rag.get_default_collection()

    mock_llm.reset()
    reset_stats()

    results = []
    with sqlite3.connect(DB_PATH) as conn, OUT_PATH.open("w", encoding="utf-8") as fout:
        for sid in priority_df["subscriber_id"]:
            item = build_brief(
                str(sid),
                conn=conn,
                model=model,
                segments_map=segments_map,
                priority_prob_map=priority_prob_map,
                collection=collection,
            )
            facts = item["facts"]
            brief = item["brief"]
            expected_phrase = expected_policy_action_substring(
                facts["risk_band"], facts["tenure_months"], facts["failed_recharges_6m"]
            )
            assert expected_phrase.lower() in brief["recommended_action"].lower(), (
                f"Rule violation for {sid}: expected {expected_phrase!r} in {brief['recommended_action']!r}"
            )
            assert brief["policy_source"] == "retention_offers_policy.txt"
            results.append(item)
            fout.write(json.dumps(item) + "\n")

    risk_counts = pd.Series([r["brief"]["risk_band"] for r in results]).value_counts().to_dict()
    action_counts = pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts().to_dict()

    print("=== TASK 5: Retention Copilot Briefs ===")
    print(f"Valid & consistent briefs: {len(results)} / {len(priority_df)}")
    print(f"Rate limits recovered: {get_stats()['rate_limit_retries']}")
    print("Risk band counts:", risk_counts)
    print("Distinct recommended action counts:")
    for act, cnt in action_counts.items():
        print(f"  [{cnt}x] {act}")
    print("\nPer-subscriber summary:")
    for r in results:
        f = r["facts"]
        b = r["brief"]
        print(
            f"  {f['subscriber_id']} | p={f['churn_probability']:.4f} | band={f['risk_band']:6s} | "
            f"ten={f['tenure_months']:2d} | fail={f['failed_recharges_6m']} | seg={f['segment']:14s} | "
            f"src={b['policy_source']} | action={b['recommended_action']}"
        )
    print(f"Wrote {OUT_PATH} ({len(results)} lines).")


if __name__ == "__main__":
    main()

