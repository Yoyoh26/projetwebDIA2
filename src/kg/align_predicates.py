#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import pandas as pd
import requests
from rdflib import Graph, Namespace, RDFS, OWL, URIRef

DEFAULT_GRAPH_INPUT = Path("kg_artifacts/initial_graph.ttl")
DEFAULT_ENTITY_LINKING_INPUT = Path("kg_artifacts/entity_linking.csv")
DEFAULT_ALIGNMENT_OUTPUT = Path("kg_artifacts/alignment.ttl")
DEFAULT_CANDIDATE_OUTPUT = Path("kg_artifacts/predicate_alignment_candidates.csv")
DEFAULT_MANUAL_OUTPUT = Path("kg_artifacts/manual_predicate_alignment.csv")
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
DEFAULT_USER_AGENT = "FilmKGProject/1.0 (academic project; contact: your_email@example.com)"
BASE_NS = "http://example.org/filmkg/"

PROPERTY_HINTS = {
    "directedBy": ("http://www.wikidata.org/prop/direct/P57", "equivalentProperty", "director"),
    "writtenBy": ("http://www.wikidata.org/prop/direct/P58", "equivalentProperty", "screenwriter"),
    "screenplayBy": ("http://www.wikidata.org/prop/direct/P58", "subPropertyOf", "screenwriter"),
    "starring": ("http://www.wikidata.org/prop/direct/P161", "equivalentProperty", "cast member"),
    "producedBy": ("http://www.wikidata.org/prop/direct/P162", "equivalentProperty", "producer"),
    "distributedBy": ("http://www.wikidata.org/prop/direct/P750", "equivalentProperty", "distributed by"),
    "productionCompany": ("http://www.wikidata.org/prop/direct/P272", "equivalentProperty", "production company"),
    "releaseDate": ("http://www.wikidata.org/prop/direct/P577", "subPropertyOf", "publication date"),
    "countryOfOrigin": ("http://www.wikidata.org/prop/direct/P495", "equivalentProperty", "country of origin"),
    "originalLanguage": ("http://www.wikidata.org/prop/direct/P364", "equivalentProperty", "original language of film or TV show"),
    "genre": ("http://www.wikidata.org/prop/direct/P136", "equivalentProperty", "genre"),
    "filmingLocation": ("http://www.wikidata.org/prop/direct/P915", "equivalentProperty", "filming location"),
    "narrativeLocation": ("http://www.wikidata.org/prop/direct/P840", "equivalentProperty", "narrative location"),
    "basedOn": ("http://www.wikidata.org/prop/direct/P144", "equivalentProperty", "based on"),
    "musicBy": ("http://www.wikidata.org/prop/direct/P86", "equivalentProperty", "composer"),
    "editedBy": ("http://www.wikidata.org/prop/direct/P1040", "equivalentProperty", "film editor"),
    "cinematographyBy": ("http://www.wikidata.org/prop/direct/P344", "equivalentProperty", "director of photography"),
    "awardReceived": ("http://www.wikidata.org/prop/direct/P166", "equivalentProperty", "award received"),
    "follows": ("http://www.wikidata.org/prop/direct/P155", "equivalentProperty", "follows"),
    "followedBy": ("http://www.wikidata.org/prop/direct/P156", "equivalentProperty", "followed by"),
}


def search_property(session: requests.Session, search_term: str, limit: int) -> list[dict]:
    params = {
        "action": "wbsearchentities",
        "format": "json",
        "language": "en",
        "search": search_term,
        "type": "property",
        "limit": str(limit),
    }
    response = session.get(WIKIDATA_API, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    return data.get("search", [])


def ensure_manual_template(path: Path) -> None:
    if path.exists():
        return
    rows = [["private_predicate", "external_uri", "alignment_kind", "comment"]]
    for private_label, (external_uri, kind, comment) in PROPERTY_HINTS.items():
        rows.append([private_label, external_uri, kind, comment])
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate predicate alignment candidates and a stronger alignment TTL file.")
    parser.add_argument("--graph-input", type=Path, default=DEFAULT_GRAPH_INPUT)
    parser.add_argument("--entity-linking-input", type=Path, default=DEFAULT_ENTITY_LINKING_INPUT)
    parser.add_argument("--alignment-output", type=Path, default=DEFAULT_ALIGNMENT_OUTPUT)
    parser.add_argument("--candidate-output", type=Path, default=DEFAULT_CANDIDATE_OUTPUT)
    parser.add_argument("--manual-output", type=Path, default=DEFAULT_MANUAL_OUTPUT)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--min-entity-confidence", type=float, default=0.7)
    parser.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_manual_template(args.manual_output)

    graph = Graph().parse(args.graph_input)
    predicates = sorted({str(p) for _, p, _ in graph if str(p).startswith(BASE_NS + "relation/")})

    session = requests.Session()
    session.headers.update({"User-Agent": args.user_agent})

    candidate_rows = []
    for predicate_uri in predicates:
        private_label = str(graph.value(URIRef(predicate_uri), RDFS.label) or predicate_uri.rsplit("/", 1)[-1])
        search_terms = [private_label]
        hint = PROPERTY_HINTS.get(private_label)
        if hint:
            search_terms.append(hint[2])
        for term in dict.fromkeys(search_terms):
            try:
                candidates = search_property(session, term, args.limit)
            except Exception as exc:
                candidate_rows.append({
                    "private_predicate": predicate_uri,
                    "private_label": private_label,
                    "search_term": term,
                    "rank": -1,
                    "external_uri": "",
                    "external_label": "",
                    "description": f"error: {exc}",
                })
                continue

            for rank, candidate in enumerate(candidates, start=1):
                candidate_rows.append({
                    "private_predicate": predicate_uri,
                    "private_label": private_label,
                    "search_term": term,
                    "rank": rank,
                    "external_uri": candidate.get("concepturi", ""),
                    "external_label": candidate.get("label", ""),
                    "description": candidate.get("description", ""),
                })
            time.sleep(args.sleep_seconds)

    args.candidate_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidate_rows).to_csv(args.candidate_output, index=False)

    alignment = Graph()
    alignment.bind("kg", Namespace(BASE_NS))
    alignment.bind("owl", OWL)
    alignment.bind("rdfs", RDFS)

    entity_df = pd.read_csv(args.entity_linking_input).fillna("")
    for row in entity_df.itertuples(index=False):
        try:
            confidence = float(row.confidence)
        except Exception:
            confidence = 0.0
        if row.external_uri and confidence >= args.min_entity_confidence:
            alignment.add((URIRef(row.private_uri), OWL.sameAs, URIRef(row.external_uri)))

    for predicate_uri in predicates:
        private_label = str(graph.value(URIRef(predicate_uri), RDFS.label) or predicate_uri.rsplit("/", 1)[-1])
        if private_label in PROPERTY_HINTS:
            external_uri, kind, _ = PROPERTY_HINTS[private_label]
            predicate = OWL.equivalentProperty if kind == "equivalentProperty" else RDFS.subPropertyOf
            alignment.add((URIRef(predicate_uri), predicate, URIRef(external_uri)))

    manual_df = pd.read_csv(args.manual_output).fillna("")
    for row in manual_df.itertuples(index=False):
        private_value = str(row.private_predicate).strip()
        external_uri = str(row.external_uri).strip()
        kind = str(row.alignment_kind).strip() or "equivalentProperty"
        if not private_value or not external_uri or private_value == "private_predicate":
            continue
        private_uri = URIRef(private_value) if private_value.startswith("http") else URIRef(BASE_NS + "relation/" + private_value)
        predicate = OWL.equivalentProperty if kind == "equivalentProperty" else RDFS.subPropertyOf
        alignment.add((private_uri, predicate, URIRef(external_uri)))

    args.alignment_output.parent.mkdir(parents=True, exist_ok=True)
    alignment.serialize(destination=args.alignment_output, format="turtle")
    print(f"Saved predicate candidates to {args.candidate_output}")
    print(f"Saved manual alignment template to {args.manual_output}")
    print(f"Saved alignment graph to {args.alignment_output}")


if __name__ == "__main__":
    main()
