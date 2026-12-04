"""Part D (Tasks 1-3): Reliable LLM Client Demos, Prompt Classification, and Validated Extraction."""

import json
from pathlib import Path
import sys
from typing import Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm, get_stats, reset_stats
import mock_llm

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}


def lc_to_llm(prompt_value) -> str:
    """Convert a LangChain PromptValue to chat message dicts and invoke call_llm."""
    messages = [
        {"role": ROLE_MAP.get(m.type, m.type), "content": str(m.content)}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


class TicketRecord(BaseModel):
    """Validated schema for extracted support ticket metadata."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task1_demos() -> None:
    """Run the four client behavior demonstrations (401/404, length, memory, 429 retries)."""
    print("=== TASK 1: Client Demonstrations ===")

    # (a) 401 without Authorization header, 404 on wrong URL
    mock_llm.reset()
    reset_stats()
    try:
        call_llm([{"role": "user", "content": "Hello"}], api_key=None)
    except RuntimeError as exc:
        print(f"  (a1) Missing Authorization -> {exc}")

    mock_llm.reset()
    reset_stats()
    try:
        call_llm(
            [{"role": "user", "content": "Hello"}],
            url="https://openrouter.ai/api/v1/wrong-endpoint",
        )
    except RuntimeError as exc:
        print(f"  (a2) Wrong URL -> {exc}")

    # (b) max_tokens=3 returns finish_reason="length"
    mock_llm.reset()
    reset_stats()
    trunc_text = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    stats_b = get_stats()
    print(
        f"  (b) max_tokens=3 -> finish_reason={stats_b['last_finish_reason']}, "
        f"truncated_count={stats_b['truncated_responses']}, text={trunc_text!r}"
    )

    # (c) Statelessness / memory via messages list
    mock_llm.reset()
    reset_stats()
    ans_alone = call_llm([{"role": "user", "content": "What is my name?"}])
    ans_with_history = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    print(f"  (c) Alone: {ans_alone!r} | With prior turn: {ans_with_history!r}")

    # (d) 30 simple calls trigger 3 rate limits (429) recovered via retries (33 total post calls)
    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    stats_d = get_stats()
    total_post_calls = int(mock_llm._state["calls"])
    print(
        f"  (d) 30 calls -> rate_limit_retries={stats_d['rate_limit_retries']}, "
        f"total_post_calls={total_post_calls}"
    )
    assert stats_d["rate_limit_retries"] == 3
    assert total_post_calls == 33


def run_task2_classification() -> None:
    """Evaluate weak, strong zero-shot, and few-shot classifier prompts on 146 readable tickets."""
    print("\n=== TASK 2: Prompt Design & Few-Shot Classification ===")
    tickets_df = pd.read_csv(RAW_DIR / "tickets.csv")
    readable = tickets_df.loc[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)
    few_shot_df = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    examples_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in few_shot_df.iterrows()
    )

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify each support ticket into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create or invent any new labels."
    )
    few_sys = f"{zero_sys}\n\nExamples:\n{examples_block}"

    results: dict[str, list[str]] = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        reset_stats()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system_instruction}"),
                ("human", "{ticket_text}"),
            ]
        ).partial(system_instruction=sys_prompt)
        chain = prompt | lc_to_llm | StrOutputParser()

        preds = [chain.invoke({"ticket_text": txt}).strip() for txt in readable["text"]]
        results[name] = preds

        valid_mask = pd.Series(preds).isin(VALID_LABELS)
        n_valid = int(valid_mask.sum())
        n_correct = int((pd.Series(preds) == readable["true_category"]).sum())
        acc = n_correct / len(readable) * 100
        retries = int(get_stats()["rate_limit_retries"] or 0)
        print(
            f"  {name:9s}: valid={n_valid}/{len(readable)}, "
            f"correct={n_correct}/{len(readable)} ({acc:.2f}%), "
            f"rate_limits_recovered={retries}"
        )

    out_df = pd.DataFrame(
        {
            "ticket_id": readable["ticket_id"],
            "true_category": readable["true_category"],
            "zero_shot": results["zero_shot"],
            "few_shot": results["few_shot"],
        }
    )
    out_df.to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)
    print(f"Wrote outputs/ticket_classification.csv ({len(out_df)} rows).")

    mistakes = readable.loc[pd.Series(results["few_shot"]) != readable["true_category"]].copy()
    mistakes["few_shot_pred"] = pd.Series(results["few_shot"]).loc[mistakes.index].values
    print("\nFew-shot misclassified tickets:")
    for _, row in mistakes.iterrows():
        print(
            f"  {row['ticket_id']} | true={row['true_category']} | pred={row['few_shot_pred']} | text={row['text']}"
        )


def run_task3_extraction() -> None:
    """Demonstrate Pydantic validation and run extraction with retry on all 150 tickets."""
    print("\n=== TASK 3: Validated Structured Extraction ===")

    # Three hand-made validation demos
    coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"  Demo 1 (urgency='3'): urgency={coerced.urgency!r} (type={type(coerced.urgency).__name__})")

    for label, kwargs in [
        ("Demo 2 (urgency=9)", {"subscriber_id": None, "category": "signal", "urgency": 9, "wants_refund": False}),
        ("Demo 3 (category='refund')", {"subscriber_id": None, "category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"  {label}: field={err['loc']}, type={err['type']}, msg={err['msg']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "TICKET EXTRACTOR. Extract ticket details as JSON.\n{format_instructions}"),
            ("human", "{ticket_text}"),
            MessagesPlaceholder(variable_name="retry_history"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    llm_chain = prompt | lc_to_llm

    tickets_df = pd.read_csv(RAW_DIR / "tickets.csv")
    mock_llm.reset()
    reset_stats()

    first_attempt_valid = 0
    retry_valid = 0
    manual_review = 0
    first_fail_non_json_prose = 0
    first_fail_non_json_unreadable = 0
    first_fail_schema_urgency = 0
    first_fail_schema_category = 0
    valid_records: list[TicketRecord] = []

    out_path = OUTPUT_DIR / "ticket_extractions.jsonl"
    with out_path.open("w", encoding="utf-8") as fout:
        for _, row in tickets_df.iterrows():
            tid = str(row["ticket_id"])
            ticket_text = str(row["text"])
            history = []
            parsed_record: TicketRecord | None = None
            attempts_used = 0

            for attempt in range(3):
                attempts_used = attempt + 1
                raw_reply = llm_chain.invoke({"ticket_text": ticket_text, "retry_history": history})
                try:
                    parsed_record = parser.invoke(raw_reply)
                    break
                except (OutputParserException, ValidationError) as exc:
                    if attempt == 0:
                        try:
                            obj = json.loads(raw_reply)
                            if isinstance(obj, dict):
                                if obj.get("urgency", 1) not in (1, 2, 3, 4, 5):
                                    first_fail_schema_urgency += 1
                                else:
                                    first_fail_schema_category += 1
                        except json.JSONDecodeError:
                            if ticket_text.strip() == "...":
                                first_fail_non_json_unreadable += 1
                            else:
                                first_fail_non_json_prose += 1
                    history.append(AIMessage(content=raw_reply))
                    history.append(HumanMessage(content=f"VALIDATION ERROR: {exc}"))

            if parsed_record is not None:
                status = "valid"
                valid_records.append(parsed_record)
                if attempts_used == 1:
                    first_attempt_valid += 1
                else:
                    retry_valid += 1
                rec_payload = json.loads(parsed_record.model_dump_json())
            else:
                status = "manual_review"
                manual_review += 1
                rec_payload = None

            fout.write(
                json.dumps(
                    {
                        "ticket_id": tid,
                        "status": status,
                        "attempts": attempts_used,
                        "record": rec_payload,
                    }
                )
                + "\n"
            )

    retries_429 = int(get_stats()["rate_limit_retries"] or 0)
    wants_refund_true = sum(1 for r in valid_records if r.wants_refund)
    null_sub_id = sum(1 for r in valid_records if r.subscriber_id is None)
    total_first_fail = (
        first_fail_non_json_prose
        + first_fail_non_json_unreadable
        + first_fail_schema_urgency
        + first_fail_schema_category
    )

    print(
        f"  Outcomes: valid_first={first_attempt_valid}, valid_after_retry={retry_valid}, "
        f"manual_review={manual_review}"
    )
    print(
        f"  First-attempt failures={total_first_fail} -> "
        f"non_json={first_fail_non_json_prose + first_fail_non_json_unreadable} "
        f"(prose={first_fail_non_json_prose}, unreadable={first_fail_non_json_unreadable}), "
        f"schema_errors={first_fail_schema_urgency + first_fail_schema_category} "
        f"(urgency_7={first_fail_schema_urgency}, bad_category={first_fail_schema_category})"
    )
    print(f"  Rate limits recovered={retries_429}")
    print(f"  Among {len(valid_records)} valid records: wants_refund=True: {wants_refund_true}, subscriber_id=null: {null_sub_id}")
    print(f"Wrote {out_path} ({len(tickets_df)} lines).")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_task1_demos()
    run_task2_classification()
    run_task3_extraction()


if __name__ == "__main__":
    main()

