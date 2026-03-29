from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rag_engine import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, RAGEngine, RagConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs RAG on a set of questions.")
    parser.add_argument("--graph-path", type=Path, default=Path("../kg_artifacts/expanded.nt"))
    parser.add_argument("--questions-json", type=Path, default=Path("../data/rag_eval_questions.json"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--output-json", type=Path, default=Path("../kg_artifacts/rag_eval_results.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("../kg_artifacts/rag_eval_results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = RAGEngine(
        RagConfig(
            graph_path=args.graph_path,
            model=args.model,
            ollama_url=args.ollama_url,
        )
    )
    questions = json.loads(args.questions_json.read_text(encoding="utf-8"))
    rows = engine.evaluate_questions(questions)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    args.output_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "question",
                "expected_answer",
                "baseline_answer",
                "sparql_query",
                "repaired",
                "row_count",
                "rag_error",
                "rag_rows_json",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"saved_json": str(args.output_json), "saved_csv": str(args.output_csv), "count": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
