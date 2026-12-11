"""Run and record actual answers. Use --full to evaluate the live Groq pipeline."""
import argparse
import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from rag import RAGIndex, load_dataset, answer_question, REFUSAL, LOCAL_MODEL

ROOT = Path(__file__).parent
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Use Sentence Transformers + FAISS + live Groq")
    parser.add_argument("--local", action="store_true", help="Evaluate the actual local Hugging Face LLM + semantic search")
    parser.add_argument("--semantic-offline", action="store_true", help="Use semantic retrieval but local answer selection")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "")
    if args.full and not api_key:
        parser.error("Set GROQ_API_KEY before running --full.")
    if sum([args.full, args.semantic_offline, args.local]) > 1:
        parser.error("Choose only one mode.")
    backend = "semantic" if args.full or args.semantic_offline or args.local else "offline"
    mode = "groq" if args.full else "local" if args.local else "offline"
    index = RAGIndex(load_dataset(), backend=backend)
    records = index.frame.set_index("id")
    cases = json.loads((ROOT / "tests/cases.json").read_text())
    rows = []
    for case in cases:
        expected_id = case["expected_id"]
        expected = records.loc[expected_id, "answer"] if expected_id else REFUSAL
        result = answer_question(index, case["question"], mode=mode, api_key=api_key,
                                 model=LOCAL_MODEL if args.local else os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
        actual_id = result.source.source_id if result.source else None
        # An API failure is not a successfully grounded refusal.
        passed = result.status == "OK" and result.answer == expected and actual_id == expected_id
        retrieved = [hit.source_id for hit in result.retrieved]
        rows.append({"type":case["type"],"question":case["question"],"expected_answer":expected,
                     "actual_answer":result.answer, "expected_source":expected_id or "",
                     "actual_source":actual_id or "", "retrieved_top_k":"; ".join(retrieved),
                     "grounded":"PASS" if passed else "FAIL", "status":result.status})
        print(f"{rows[-1]['grounded']:4} | {case['question']} | {actual_id or 'REFUSAL'}")
    path = ROOT / "tests" / ("test_results_full.csv" if args.full else "test_results_local.csv" if args.local else "test_results_semantic.csv" if args.semantic_offline else "test_results.csv")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f"{sum(r['grounded']=='PASS' for r in rows)}/{len(rows)} passed. Report: {path.name}")
    return 0 if all(r['grounded']=='PASS' for r in rows) else 1

if __name__ == "__main__":
    raise SystemExit(main())
