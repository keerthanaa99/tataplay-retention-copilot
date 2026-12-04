"""Part D (Task 4): Retrieval-Augmented Policy Assistant using ChromaDB and mock_llm."""

from pathlib import Path
import re

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

from llm_client import call_llm, reset_stats
import mock_llm

POLICIES_DIR = Path("data/policies")
EVAL_PATH = Path("data/raw/policy_eval.csv")
OUTPUT_DIR = Path("outputs")

EMBEDDING_FN = embedding_functions.ONNXMiniLM_L6_V2()
FALLBACK_ANSWER = "I don't have enough information to answer that."
DEFAULT_THRESHOLD = 0.32

_ACTIVE_COLLECTION = None


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks without trailing pure-overlap stubs."""
    step = size - overlap
    if step <= 0:
        raise ValueError("Chunk size must be greater than overlap.")
    chunks: list[str] = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def build_policy_collection(
    size: int = 400,
    overlap: int = 60,
    collection_name: str = "tataplay_policies",
) -> tuple[chromadb.Collection, dict[str, int]]:
    """Chunk all policy files and index them into an in-memory cosine ChromaDB collection."""
    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FN,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, str | int]] = []
    counts_by_file: dict[str, int] = {}

    for path in sorted(POLICIES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        counts_by_file[path.name] = len(chunks)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{path.name}::chunk_{idx}")
            docs.append(chunk)
            metas.append({"source": path.name, "chunk": idx})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, counts_by_file


def get_default_collection() -> chromadb.Collection:
    """Lazily build and cache the default (size=400, overlap=60) policy collection."""
    global _ACTIVE_COLLECTION
    if _ACTIVE_COLLECTION is None:
        _ACTIVE_COLLECTION, _ = build_policy_collection(size=400, overlap=60, collection_name="tataplay_policies")
    return _ACTIVE_COLLECTION


def retrieve(
    query: str,
    k: int = 3,
    collection: chromadb.Collection | None = None,
) -> list[dict[str, str | float]]:
    """Retrieve the top-k policy chunks with cosine similarity (1 - distance)."""
    col = collection or get_default_collection()
    res = col.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict[str, str | float]] = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(
            {
                "source": str(meta["source"]),
                "similarity": float(1.0 - dist),
                "text": str(doc),
            }
        )
    return hits


def format_context(hits: list[dict[str, str | float]]) -> str:
    """Format retrieved chunks with [source] headers separated by blank lines."""
    return "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)


def answer(
    question: str,
    threshold: float = DEFAULT_THRESHOLD,
    grounded: bool = True,
    collection: chromadb.Collection | None = None,
) -> tuple[str, list[str]]:
    """Answer a policy question using retrieved context and optional similarity gating."""
    hits = retrieve(question, k=3, collection=collection)
    if grounded and (not hits or float(hits[0]["similarity"]) < threshold):
        return FALLBACK_ANSWER, []

    context_str = format_context(hits)
    if grounded:
        sys_msg = (
            "POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say I don't have enough information to answer that."
        )
    else:
        sys_msg = "POLICY ASSISTANT. Answer the question."

    user_msg = f"CONTEXT:\n{context_str}\nQUESTION:\n{question}"
    reply = call_llm(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
    )
    return reply, [str(h["source"]) for h in hits]


def keyword_baseline_predict(question: str, policy_vocab: dict[str, set[str]]) -> str:
    """Pick the policy file sharing the most non-stopword tokens with the question (ties alphabetically)."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    return max(sorted(policy_vocab), key=lambda fname: len(q_words & policy_vocab[fname]))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    global _ACTIVE_COLLECTION

    # (a)-(b) Build default 400/60 collection
    col_400, counts_400 = build_policy_collection(size=400, overlap=60, collection_name="tataplay_policies_400")
    _ACTIVE_COLLECTION = col_400
    print("=== TASK 4(a)-(b): Chunking & Indexing (size=400, overlap=60) ===")
    print(f"Total chunks={sum(counts_400.values())}, per_file={counts_400}")

    # (c) Retrieval evaluation
    eval_df = pd.read_csv(EVAL_PATH)
    eval_df["expected_file"] = eval_df["expected_file"].fillna("")
    eval_df["expected_fact"] = eval_df["expected_fact"].fillna("")

    policy_vocab = {
        p.name: set(re.findall(r"[a-z]+", p.read_text(encoding="utf-8").lower())) - mock_llm.STOP
        for p in sorted(POLICIES_DIR.glob("*.txt"))
    }

    ans_sims: list[float] = []
    unans_sims: list[float] = []
    top1_hits = 0
    top3_hits = 0
    kw_hits = 0
    rows_eval = []

    for _, row in eval_df.iterrows():
        q = str(row["question"])
        exp_file = str(row["expected_file"])
        hits = retrieve(q, k=3, collection=col_400)
        top1_src = str(hits[0]["source"])
        top1_sim = float(hits[0]["similarity"])
        sources_3 = [str(h["source"]) for h in hits]
        hit3 = bool(exp_file and exp_file in sources_3)
        hit1 = bool(exp_file and exp_file == top1_src)

        if exp_file:
            ans_sims.append(top1_sim)
            if hit1:
                top1_hits += 1
            if hit3:
                top3_hits += 1
            if keyword_baseline_predict(q, policy_vocab) == exp_file:
                kw_hits += 1
        else:
            unans_sims.append(top1_sim)

        rows_eval.append(
            {
                "question": q,
                "expected_file": exp_file,
                "top1_source": top1_src,
                "top1_similarity": round(top1_sim, 4),
                "hit_at_3": hit3,
                "hits": hits,
                "expected_fact": str(row["expected_fact"]),
            }
        )

    min_ans = min(ans_sims)
    max_ans = max(ans_sims)
    mean_ans = sum(ans_sims) / len(ans_sims)
    max_unans = max(unans_sims)
    threshold = round((min_ans + max_unans) / 2.0, 2)
    margin = min_ans - max_unans

    print("\n=== TASK 4(c): Retrieval Evaluation ===")
    print(f"Answerable (12): top-3 hits={top3_hits}/12, top-1 hits={top1_hits}/12")
    print(f"Answerable top-1 sim range: {min_ans:.3f} to {max_ans:.3f} (mean={mean_ans:.3f})")
    print(f"Unanswerable top-1 sims: {[round(s, 3) for s in unans_sims]}")
    print(f"Keyword baseline top-1: {kw_hits}/12")
    print(f"Calibrated threshold={threshold:.2f} (margin={margin:.3f})")

    # (d) Grounded vs ungrounded answers
    mock_llm.reset()
    reset_stats()
    grounded_facts_ok = 0
    ungrounded_refusals = 0
    rag_rows = []
    for item in rows_eval:
        g_ans, _ = answer(item["question"], threshold=threshold, grounded=True, collection=col_400)
        u_ans, _ = answer(item["question"], threshold=threshold, grounded=False, collection=col_400)
        if item["expected_file"]:
            if item["expected_fact"].lower() in g_ans.lower():
                grounded_facts_ok += 1
        else:
            if g_ans == FALLBACK_ANSWER:
                ungrounded_refusals += 1
        rag_rows.append(
            {
                "question": item["question"],
                "expected_file": item["expected_file"],
                "top1_source": item["top1_source"],
                "top1_similarity": item["top1_similarity"],
                "hit_at_3": item["hit_at_3"],
                "grounded_answer": g_ans,
                "ungrounded_answer": u_ans,
            }
        )

    rag_df = pd.DataFrame(rag_rows)
    rag_df.to_csv(OUTPUT_DIR / "rag_eval.csv", index=False)
    print("\n=== TASK 4(d): Grounded vs Ungrounded Answers ===")
    print(f"Grounded answerable containing expected fact: {grounded_facts_ok}/12")
    print(f"Unanswerable getting exact fallback: {ungrounded_refusals}/4")
    print(f"Wrote outputs/rag_eval.csv ({len(rag_df)} rows).")

    # (e) Chunk size matters: size=200, overlap=30
    col_200, counts_200 = build_policy_collection(size=200, overlap=30, collection_name="tataplay_policies_200")
    mock_llm.reset()
    reset_stats()
    facts_in_chunks_200 = 0
    facts_in_answers_200 = 0
    for item in rows_eval:
        if not item["expected_file"]:
            continue
        hits_200 = retrieve(item["question"], k=3, collection=col_200)
        combined_text = " ".join(str(h["text"]) for h in hits_200)
        if item["expected_fact"].lower() in combined_text.lower():
            facts_in_chunks_200 += 1
        g_ans_200, _ = answer(item["question"], threshold=threshold, grounded=True, collection=col_200)
        if item["expected_fact"].lower() in g_ans_200.lower():
            facts_in_answers_200 += 1

    print("\n=== TASK 4(e): Smaller Chunk Size (size=200, overlap=30) ===")
    print(f"Total chunks={sum(counts_200.values())}, per_file={counts_200}")
    print(f"Expected fact in top-3 chunks: {facts_in_chunks_200}/12")
    print(f"Grounded answers containing expected fact: {facts_in_answers_200}/12")


if __name__ == "__main__":
    main()

