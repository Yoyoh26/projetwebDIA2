from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests
from rdflib import Graph

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "gemma:2b"

SPARQL_CODE_BLOCK_RE = re.compile(r"```(?:sparql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

USEFUL_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "wd": "http://www.wikidata.org/entity/",
    "wdt": "http://www.wikidata.org/prop/direct/",
    "filmkg": "http://example.org/filmkg/",
}

KNOWN_URI_LABELS = {
    "http://www.wikidata.org/prop/direct/P31": "instance of",
    "http://www.wikidata.org/entity/Q11424": "film",
    "http://www.wikidata.org/prop/direct/P57": "director",
    "http://www.wikidata.org/prop/direct/P161": "cast member",
    "http://www.wikidata.org/prop/direct/P136": "genre",
    "http://www.wikidata.org/prop/direct/P577": "publication date",
    "http://www.wikidata.org/prop/direct/P495": "country of origin",
    "http://www.wikidata.org/prop/direct/P364": "original language of film or TV show",
    "http://www.wikidata.org/prop/direct/P272": "production company",
    "http://www.wikidata.org/prop/direct/P344": "director of photography",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type": "rdf:type",
    "http://www.w3.org/2000/01/rdf-schema#label": "label",
    "http://example.org/filmkg/Film": "Film",
    "http://example.org/filmkg/Person": "Person",
    "http://example.org/filmkg/Place": "Place",
    "http://example.org/filmkg/Organization": "Organization",
    "http://example.org/filmkg/Entity": "Entity",
    "http://example.org/filmkg/relation/directedBy": "directedBy",
    "http://example.org/filmkg/relation/starring": "starring",
    "http://example.org/filmkg/relation/releaseDate": "releaseDate",
    "http://example.org/filmkg/relation/producedBy": "producedBy",
    "http://example.org/filmkg/relation/productionCompany": "productionCompany",
    "http://example.org/filmkg/relation/writtenBy": "writtenBy",
    "http://example.org/filmkg/relation/awardReceived": "awardReceived",
    "http://example.org/filmkg/relation/narrativeLocation": "narrativeLocation",
}

CANONICAL_PATTERNS = [
    (
        "Films",
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?entity WHERE { ?entity wdt:P31 wd:Q11424 . } LIMIT 50",
    ),
    (
        "Directors",
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?film ?director WHERE { ?film wdt:P57 ?director . } LIMIT 50",
    ),
    (
        "Cast members",
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?film ?actor WHERE { ?film wdt:P161 ?actor . } LIMIT 50",
    ),
    (
        "Genres",
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?film ?genre WHERE { ?film wdt:P136 ?genre . } LIMIT 50",
    ),
    (
        "Release dates",
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?film ?date WHERE { ?film wdt:P577 ?date . } LIMIT 50",
    ),
]

@dataclass
class RagConfig:
    graph_path: Path
    ollama_url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_MODEL
    max_predicates: int = 80
    max_classes: int = 40
    sample_triples: int = 20
    request_timeout: int = 120


class RAGEngine:
    def __init__(self, config: RagConfig):
        self.config = config
        self.graph = self._load_graph(config.graph_path)
        self.schema_summary = self.build_schema_summary()

    def _load_graph(self, path: Path) -> Graph:
        graph = Graph()
        suffix = path.suffix.lower()
        if suffix == ".ttl":
            fmt = "turtle"
        elif suffix == ".nt":
            fmt = "nt"
        elif suffix in {".rdf", ".xml"}:
            fmt = "xml"
        else:
            fmt = None
        graph.parse(path, format=fmt)
        return graph

    def ask_local_llm(self, prompt: str) -> str:
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
        }
        response = requests.post(
            self.config.ollama_url,
            json=payload,
            timeout=self.config.request_timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    def _shorten_uri(self, value: str) -> str:
        for prefix, ns in USEFUL_PREFIXES.items():
            if value.startswith(ns):
                return f"{prefix}:{value[len(ns):]}"
        return value

    def _label_or_short(self, value: str) -> str:
        return KNOWN_URI_LABELS.get(value, self._shorten_uri(value))

    def _format_object(self, value: str) -> str:
        if value.startswith("http://") or value.startswith("https://"):
            return self._shorten_uri(value)
        return value
    
    def get_prefix_block(self) -> str:
        lines = [f"PREFIX {prefix}: <{uri}>" for prefix, uri in USEFUL_PREFIXES.items()]
        return "\n".join(lines)

    def list_distinct_predicates(self, limit: Optional[int] = None) -> List[str]:
        limit = limit or self.config.max_predicates
        query = f"""
        SELECT DISTINCT ?p WHERE {{
          ?s ?p ?o .
        }}
        LIMIT {limit}
        """
        return [str(row.p) for row in self.graph.query(query)]

    def list_distinct_classes(self, limit: Optional[int] = None) -> List[str]:
        limit = limit or self.config.max_classes
        query = f"""
        SELECT DISTINCT ?cls WHERE {{
          ?s a ?cls .
        }}
        LIMIT {limit}
        """
        return [str(row.cls) for row in self.graph.query(query)]

    def sample_triples(self, limit: Optional[int] = None) -> List[Tuple[str, str, str]]:
        limit = limit or self.config.sample_triples

        priority_patterns = [
            ("http://www.wikidata.org/prop/direct/P31", "http://www.wikidata.org/entity/Q11424"),
            ("http://www.wikidata.org/prop/direct/P57", None),
            ("http://www.wikidata.org/prop/direct/P161", None),
            ("http://www.wikidata.org/prop/direct/P136", None),
            ("http://www.wikidata.org/prop/direct/P577", None),
        ]

        collected: List[Tuple[str, str, str]] = []
        seen = set()

        for predicate, obj in priority_patterns:
            if obj is None:
                query = f"""
                SELECT ?s ?p ?o WHERE {{
                  ?s <{predicate}> ?o .
                  BIND(<{predicate}> AS ?p)
                }}
                LIMIT {limit}
                """
            else:
                query = f"""
                SELECT ?s ?p ?o WHERE {{
                  ?s <{predicate}> <{obj}> .
                  BIND(<{predicate}> AS ?p)
                  BIND(<{obj}> AS ?o)
                }}
                LIMIT {limit}
                """
            for row in self.graph.query(query):
                triple = (str(row.s), str(row.p), str(row.o))
                if triple not in seen:
                    seen.add(triple)
                    collected.append(triple)
                if len(collected) >= limit:
                    return collected

        fallback_query = f"""
        SELECT ?s ?p ?o WHERE {{
          ?s ?p ?o .
        }}
        LIMIT {limit * 3}
        """
        for row in self.graph.query(fallback_query):
            triple = (str(row.s), str(row.p), str(row.o))
            if triple not in seen:
                seen.add(triple)
                collected.append(triple)
            if len(collected) >= limit:
                break

        return collected

    def build_schema_summary(self) -> str:
        prefixes = self.get_prefix_block()

        predicates = self.list_distinct_predicates()
        classes = self.list_distinct_classes()
        samples = self.sample_triples()

        predicate_lines = []
        for p in predicates:
            predicate_lines.append(f"- {self._shorten_uri(p)} = {self._label_or_short(p)}")

        class_lines = []
        for c in classes:
            class_lines.append(f"- {self._shorten_uri(c)} = {self._label_or_short(c)}")

        key_mapping_lines = [
            "- wdt:P31 = instance of",
            "- wd:Q11424 = film",
            "- wdt:P57 = director",
            "- wdt:P161 = cast member",
            "- wdt:P136 = genre",
            "- wdt:P577 = publication date",
            "- wdt:P495 = country of origin",
            "- wdt:P364 = original language of film or TV show",
            "- wdt:P272 = production company",
            "- wdt:P344 = director of photography",
            "- filmkg:Film = local film class",
            "- filmkg:Person = local person class",
            "- filmkg:Organization = local organization class",
            "- filmkg:Place = local place class",
        ]

        pattern_lines = []
        for title, pattern in CANONICAL_PATTERNS:
            pattern_lines.append(f"- {title}:\n{pattern}")

        sample_lines = []
        for s, p, o in samples:
            sample_lines.append(
                f"- {self._shorten_uri(s)} {self._shorten_uri(p)} {self._format_object(o)}"
            )

        summary = f"""
{prefixes}

# Domain
This is a local RDF graph centered on films and related entities.

# Key mappings
{chr(10).join(key_mapping_lines)}

# Predicates present in the graph
{chr(10).join(predicate_lines)}

# Classes present in the graph
{chr(10).join(class_lines)}

# Canonical query patterns
{chr(10).join(pattern_lines)}

# Sample triples
{chr(10).join(sample_lines)}
"""
        return summary.strip()

    def extract_code_block(self, text: str) -> str:
        match = SPARQL_CODE_BLOCK_RE.search(text)
        if match:
            return match.group(1).strip()
        return text.strip()

    def make_sparql_prompt(self, question: str) -> str:
        return f"""
You are a SPARQL generator for a LOCAL RDF graph. Convert the QUESTION into a valid SPARQL 1.1 SELECT query.

Follow strictly:
- Use ONLY prefixes, predicates, classes, and entities shown in the SCHEMA SUMMARY.
- Do NOT invent predicates, classes, or entities.
- For this graph, if the question asks which entities are films or typed as film, use EXACTLY:
  ?entity wdt:P31 wd:Q11424 .
- In this graph, prefer wdt:P31 over rdf:type for Wikidata film typing queries.
- If you use wd:, wdt:, filmkg:, rdf:, or rdfs:, you MUST declare every prefix you use the corresponding PREFIX in the query.
- For aggregate questions, use COUNT(DISTINCT ?x) when counting entities such as films.
- When using GROUP BY and HAVING, write the aggregate expression directly in HAVING.
- Do NOT use an alias such as ?countVar inside HAVING.
- For questions like "more than N films", use:
  HAVING (COUNT(DISTINCT ?film) > N)
- When the question asks for the count, return it in SELECT, for example:
  SELECT ?actor (COUNT(DISTINCT ?film) AS ?filmCount)
- Do NOT answer in natural language.
- Return ONLY one valid SPARQL SELECT query inside a single ```sparql code block.
- No explanation outside the code block.

SCHEMA SUMMARY:
{self.schema_summary}

QUESTION:
{question}
""".strip()

    def make_repair_prompt(self, question: str, bad_query: str, error_message: str) -> str:
        return f"""
You are fixing a SPARQL query for an RDF graph.
The previous SPARQL failed.

Return a corrected SPARQL SELECT query.

Rules:
- Use ONLY prefixes, predicates, classes, and entities shown in the SCHEMA SUMMARY.
- Do NOT invent predicates, classes, or entities.
- For this graph, if the question asks which entities are films or typed as film, use EXACTLY:
  ?entity wdt:P31 wd:Q11424 .
- In this graph, prefer wdt:P31 over rdf:type for Wikidata film typing queries.
- If you use wd:, wdt:, filmkg:, rdf:, or rdfs:, you MUST declare every prefix you use the corresponding PREFIX in the query.
- For aggregate questions, use COUNT(DISTINCT ?x) when counting entities such as films.
- When using GROUP BY and HAVING, write the aggregate expression directly in HAVING.
- Do NOT use an alias such as ?countVar inside HAVING.
- For questions like "more than N films", use:
  HAVING (COUNT(DISTINCT ?film) > N)
- When the question asks for the count, return it in SELECT, for example:
  SELECT ?actor (COUNT(DISTINCT ?film) AS ?filmCount)
- Do NOT use invalid syntax.
- Do NOT answer in natural language.
- Return ONLY one corrected SPARQL query inside a single ```sparql code block.


SCHEMA SUMMARY:
{self.schema_summary}

QUESTION:
{question}

BAD QUERY:
{bad_query}

ERROR MESSAGE:
{error_message}
""".strip()

    def make_baseline_prompt(self, question: str) -> str:
        return f"Answer the question as best as you can without external tools.\n\nQuestion: {question}"

    def generate_sparql(self, question: str) -> str:
        raw = self.ask_local_llm(self.make_sparql_prompt(question))
        return self.extract_code_block(raw)

    def repair_sparql(self, question: str, bad_query: str, error_message: str) -> str:
        raw = self.ask_local_llm(self.make_repair_prompt(question, bad_query, error_message))
        return self.extract_code_block(raw)

    def ensure_required_prefixes(self, query: str) -> str:
        prefix_map = {
            "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "xsd": "http://www.w3.org/2001/XMLSchema#",
            "owl": "http://www.w3.org/2002/07/owl#",
            "wd": "http://www.wikidata.org/entity/",
            "wdt": "http://www.wikidata.org/prop/direct/",
            "filmkg": "http://example.org/filmkg/",
        }

        existing_prefixes = {
            m.group(1)
            for m in re.finditer(r"(?im)^\s*PREFIX\s+([A-Za-z][\w\-]*)\s*:", query)
        }

        needed = []
        for prefix, uri in prefix_map.items():
            if f"{prefix}:" in query and prefix not in existing_prefixes:
                needed.append(f"PREFIX {prefix}: <{uri}>")

        if needed:
            return "\n".join(needed) + "\n" + query
        return query

    def run_sparql(self, query: str, max_rows: int = 20) -> Dict[str, Any]:
        query = self.ensure_required_prefixes(query)
        result = self.graph.query(query)
        variables = [str(v) for v in result.vars]
        rows = [tuple(str(cell) for cell in row) for row in result]
        return {
            "vars": variables,
            "rows": rows[:max_rows],
            "row_count": len(rows),
        }

    def answer_no_rag(self, question: str) -> str:
        return self.ask_local_llm(self.make_baseline_prompt(question))

    def answer_with_rag(self, question: str, try_repair: bool = True) -> Dict[str, Any]:
        query = self.generate_sparql(question)
        
        try:
            result = self.run_sparql(query)
            return {
                "question": question,
                "query": query,
                "repaired": False,
                "error": None,
                **result,
            }
        except Exception as exc:
            first_error = str(exc)
            if not try_repair:
                return {
                    "question": question,
                    "query": query,
                    "repaired": False,
                    "error": first_error,
                    "vars": [],
                    "rows": [],
                    "row_count": 0,
                }

            repaired_query = self.repair_sparql(question, query, first_error)
            try:
                result = self.run_sparql(repaired_query)
                return {
                    "question": question,
                    "query": repaired_query,
                    "original_query": query,
                    "repaired": True,
                    "error": None,
                    **result,
                }
            except Exception as exc2:
                return {
                    "question": question,
                    "query": repaired_query,
                    "original_query": query,
                    "repaired": True,
                    "error": str(exc2),
                    "vars": [],
                    "rows": [],
                    "row_count": 0,
                }

    def answer_question(self, question: str) -> Dict[str, Any]:
        baseline = self.answer_no_rag(question)
        rag_result = self.answer_with_rag(question, try_repair=True)
        return {
            "question": question,
            "baseline_answer": baseline,
            "rag_result": rag_result,
        }

    def evaluate_questions(self, questions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for item in questions:
            question = item["question"]
            expected = item.get("expected_answer", "")
            response = self.answer_question(question)
            rag = response["rag_result"]
            rows.append(
                {
                    "question": question,
                    "expected_answer": expected,
                    "baseline_answer": response["baseline_answer"],
                    "sparql_query": rag.get("query", ""),
                    "repaired": rag.get("repaired", False),
                    "row_count": rag.get("row_count", 0),
                    "rag_error": rag.get("error"),
                    "rag_rows_json": json.dumps(rag.get("rows", []), ensure_ascii=False),
                }
            )
        return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG with RDF/SPARQL and Ollama.")
    parser.add_argument("--graph-path", type=Path, default=Path("../kg_artifacts/expanded.nt"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--mode", type=str, choices=["cli", "eval"], default="cli")
    parser.add_argument("--questions-json", type=Path, default=Path("../data/rag_eval_questions.json"))
    parser.add_argument("--eval-output", type=Path, default=Path("../kg_artifacts/rag_eval_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RagConfig(
        graph_path=args.graph_path,
        model=args.model,
        ollama_url=args.ollama_url,
    )
    engine = RAGEngine(config)

    if args.mode == "eval":
        questions = json.loads(args.questions_json.read_text(encoding="utf-8"))
        rows = engine.evaluate_questions(questions)
        args.eval_output.parent.mkdir(parents=True, exist_ok=True)
        args.eval_output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"saved": str(args.eval_output), "count": len(rows)}, indent=2))
        return

    print(f"Loaded graph with {len(engine.graph)} triples")
    print("Type 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        payload = engine.answer_question(question)
        print("\n--- Baseline ---")
        print(payload["baseline_answer"])
        rag = payload["rag_result"]
        print("\n--- RAG ---")
        if rag.get("error"):
            print(f"Error: {rag['error']}")
        print("Repaired:", rag.get("repaired", False))
        print("SPARQL:")
        print(rag.get("query", ""))
        if rag.get("rows"):
            print("Results:")
            print(" | ".join(rag["vars"]))
            for row in rag["rows"]:
                print(" | ".join(row))
        else:
            print("No rows returned.")


if __name__ == "__main__":
    main()
