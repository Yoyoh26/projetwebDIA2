#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import requests
from rdflib import Graph, URIRef, RDF, RDFS

DEFAULT_GRAPH_INPUT = Path("kg_artifacts/initial_graph.ttl")
DEFAULT_CRAWLER_INPUT = Path("data/crawler_output.jsonl")
DEFAULT_OUTPUT = Path("kg_artifacts/entity_linking.csv")
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
DEFAULT_USER_AGENT = "FilmKGProject/1.0 (academic project; contact: your_email@example.com)"
BASE_NS = "http://example.org/filmkg/"

CLASS_KEYWORDS = {
    "Person": ["person", "actor", "actress", "film director", "screenwriter", "producer"],
    "Organization": ["organization", "company", "studio", "distributor", "production company"],
    "Place": ["city", "country", "state", "region", "place"],
    "Film": ["film", "movie", "feature film", "documentary film", "animated film", "short film"],
}


def normalize(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def slugify(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", " ", str(text))
    parts = [p for p in text.strip().split() if p]
    return "_".join(parts[:20]) or "unnamed"


def load_entities_from_graph(graph_path: Path) -> list[dict]:
    g = Graph().parse(graph_path)
    entities = []
    for subject in sorted({s for s in g.subjects() if isinstance(s, URIRef) and "/entity/" in str(s)}):
        label = g.value(subject, RDFS.label)
        classes = [str(o).rsplit("/", 1)[-1] for o in g.objects(subject, RDF.type) if str(o).startswith(BASE_NS)]
        entity_class = next((c for c in classes if c != "Entity"), "Entity")
        if label:
            entities.append({
                "private_uri": str(subject),
                "label": str(label),
                "entity_class": entity_class,
                "source": "graph",
            })
    return entities


def load_film_titles_from_crawler(crawler_path: Path) -> list[dict]:
    if not crawler_path.exists():
        return []
    rows = []
    seen = set()
    with crawler_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            title = str(record.get("title", "")).strip()
            if not title:
                continue
            key = normalize(title)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "private_uri": f"{BASE_NS}entity/{slugify(title)}",
                "label": title,
                "entity_class": "Film",
                "source": "crawler_title",
            })
    return rows


def deduplicate_entities(rows: list[dict]) -> list[dict]:
    kept = {}
    priority = {"crawler_title": 0, "graph": 1}
    for row in rows:
        key = (normalize(row["label"]), row["entity_class"])
        current = kept.get(key)
        if current is None or priority.get(row["source"], 9) < priority.get(current["source"], 9):
            kept[key] = row
    return list(kept.values())


def score_candidate(label: str, entity_class: str, candidate: dict, rank: int) -> float:
    candidate_label = normalize(candidate.get("label", ""))
    target_label = normalize(label)
    description = normalize(candidate.get("description", ""))
    score = 0.0

    if candidate_label == target_label:
        score += 0.7
    elif target_label and target_label in candidate_label:
        score += 0.4

    target_tokens = set(target_label.split())
    candidate_tokens = set(candidate_label.split())
    if target_tokens:
        score += 0.2 * (len(target_tokens & candidate_tokens) / len(target_tokens))

    for keyword in CLASS_KEYWORDS.get(entity_class, []):
        if keyword in description:
            score += 0.15
            break

    if entity_class == "Film" and any(ch.isdigit() for ch in label):
        if any(token.isdigit() for token in candidate_label.split()):
            score += 0.05

    score += max(0.0, 0.05 - 0.01 * rank)
    return min(score, 0.99)


def search_wikidata(session: requests.Session, label: str, entity_class: str, limit: int) -> list[dict]:
    searches = [label]
    if entity_class == "Film" and "film" not in label.lower():
        searches.append(f"{label} film")

    all_candidates = []
    seen = set()
    for query in searches:
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": "en",
            "search": query,
            "type": "item",
            "limit": str(limit),
        }
        response = session.get(WIKIDATA_API, params=params, timeout=30)
        response.raise_for_status()
        for candidate in response.json().get("search", []):
            cid = candidate.get("id")
            if cid and cid not in seen:
                seen.add(cid)
                all_candidates.append(candidate)
    return all_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Link private entities and crawler film titles to Wikidata.")
    parser.add_argument("--graph-input", type=Path, default=DEFAULT_GRAPH_INPUT)
    parser.add_argument("--crawler-input", type=Path, default=DEFAULT_CRAWLER_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--min-confidence", type=float, default=0.45)
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph_entities = load_entities_from_graph(args.graph_input)
    crawler_film_titles = load_film_titles_from_crawler(args.crawler_input)
    entities = deduplicate_entities(graph_entities + crawler_film_titles)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": args.user_agent})

    rows = []
    for index, entity in enumerate(entities, start=1):
        label = entity["label"]
        try:
            candidates = search_wikidata(session, label, entity["entity_class"], args.limit)
        except Exception as exc:
            rows.append({**entity, "external_uri": "", "external_label": "", "description": "", "confidence": 0.0, "status": f"error: {exc}"})
            continue

        best = None
        best_score = 0.0
        for rank, candidate in enumerate(candidates):
            score = score_candidate(label, entity["entity_class"], candidate, rank)
            if score > best_score:
                best_score = score
                best = candidate

        threshold = args.min_confidence if entity["entity_class"] != "Film" else max(0.4, args.min_confidence - 0.05)
        if best and best_score >= threshold:
            rows.append({
                **entity,
                "external_uri": best.get("concepturi", ""),
                "external_label": best.get("label", ""),
                "description": best.get("description", ""),
                "confidence": round(best_score, 4),
                "status": "linked",
            })
        else:
            rows.append({**entity, "external_uri": "", "external_label": "", "description": "", "confidence": round(best_score, 4), "status": "not_found"})

        if index % 50 == 0:
            print(f"Processed {index}/{len(entities)} entities")
        time.sleep(args.sleep_seconds)

    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "private_uri", "label", "entity_class", "source", "external_uri",
                "external_label", "description", "confidence", "status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    linked = sum(1 for row in rows if row["external_uri"])
    linked_films = sum(1 for row in rows if row["external_uri"] and row["entity_class"] == "Film")
    print(f"Saved entity linking file to {args.output}")
    print(f"Linked {linked}/{len(rows)} entities")
    print(f"Linked film seeds: {linked_films}")


if __name__ == "__main__":
    main()
