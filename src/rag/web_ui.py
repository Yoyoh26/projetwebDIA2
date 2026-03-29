from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, render_template, request

from rag_engine import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, RAGEngine, RagConfig


def create_app(graph_path: Path, model: str, ollama_url: str) -> Flask:
    app = Flask(__name__)
    engine = RAGEngine(
        RagConfig(
            graph_path=graph_path,
            model=model,
            ollama_url=ollama_url,
        )
    )

    @app.route("/", methods=["GET", "POST"])
    def index():
        context = {
            "question": "",
            "baseline_answer": "",
            "rag_result": None,
            "model": model,
            "graph_path": str(graph_path),
            "triple_count": len(engine.graph),
        }
        if request.method == "POST":
            question = request.form.get("question", "").strip()
            context["question"] = question
            if question:
                payload = engine.answer_question(question)
                context["baseline_answer"] = payload["baseline_answer"]
                context["rag_result"] = payload["rag_result"]
        return render_template("index.html", **context)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lab 6 web UI.")
    parser.add_argument("--graph-path", type=Path, default=Path("../kg_artifacts/expanded.nt"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.graph_path, args.model, args.ollama_url)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
