#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import requests
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDFS

DEFAULT_INITIAL_GRAPH = Path("kg_artifacts/initial_graph.ttl")
DEFAULT_ENTITY_LINKING = Path("kg_artifacts/entity_linking.csv")
DEFAULT_ALIGNMENT = Path("kg_artifacts/alignment.ttl")
DEFAULT_EXPANDED_OUTPUT = Path("kg_artifacts/expanded.nt")
DEFAULT_STATS_OUTPUT = Path("kg_artifacts/kb_stats.json")
SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
DEFAULT_USER_AGENT = "FilmKGProject/1.0 (academic project; contact: your_email@example.com)"

DEFAULT_PROPERTIES = [
    "http://www.wikidata.org/prop/direct/P31",   # instance of
    "http://www.wikidata.org/prop/direct/P57",   # director
    "http://www.wikidata.org/prop/direct/P58",   # screenwriter
    "http://www.wikidata.org/prop/direct/P161",  # cast member
    "http://www.wikidata.org/prop/direct/P162",  # producer
    "http://www.wikidata.org/prop/direct/P136",  # genre
    "http://www.wikidata.org/prop/direct/P272",  # production company
    "http://www.wikidata.org/prop/direct/P495",  # country of origin
    "http://www.wikidata.org/prop/direct/P577",  # publication date
    "http://www.wikidata.org/prop/direct/P750",  # distributed by
    "http://www.wikidata.org/prop/direct/P364",  # original language
    "http://www.wikidata.org/prop/direct/P840",  # narrative location
    "http://www.wikidata.org/prop/direct/P915",  # filming location
    "http://www.wikidata.org/prop/direct/P144",  # based on
    "http://www.wikidata.org/prop/direct/P179",  # part of the series
    "http://www.wikidata.org/prop/direct/P155",  # follows
    "http://www.wikidata.org/prop/direct/P156",  # followed by
    "http://www.wikidata.org/prop/direct/P86",   # composer
    "http://www.wikidata.org/prop/direct/P344",  # director of photography
    "http://www.wikidata.org/prop/direct/P1040", # film editor
]

DISCOVERY_PROPERTIES = [
    "http://www.wikidata.org/prop/direct/P57",
    "http://www.wikidata.org/prop/direct/P161",
    "http://www.wikidata.org/prop/direct/P136",
    "http://www.wikidata.org/prop/direct/P495",
    "http://www.wikidata.org/prop/direct/P364",
    "http://www.wikidata.org/prop/direct/P144",
    "http://www.wikidata.org/prop/direct/P179",
    "http://www.wikidata.org/prop/direct/P272",
    "http://www.wikidata.org/prop/direct/P86",
]

FILM_INSTANCE_FILTER = "?film <http://www.wikidata.org/prop/direct/P31>/<http://www.wikidata.org/prop/direct/P279>* <http://www.wikidata.org/entity/Q11424> ."


def qid_from_uri(uri: str) -> str | None:
    value = str(uri).rstrip("/")
    if "/entity/" not in value:
        return None
    qid = value.rsplit("/", 1)[-1]
    return qid if qid.startswith("Q") else None


def property_whitelist(alignment_path: Path) -> list[str]:
    values = set(DEFAULT_PROPERTIES)
    if alignment_path.exists():
        graph = Graph().parse(alignment_path)
        for _, _, obj in graph.triples((None, OWL.equivalentProperty, None)):
            if str(obj).startswith("http://www.wikidata.org/prop/direct/"):
                values.add(str(obj))
        for _, _, obj in graph.triples((None, RDFS.subPropertyOf, None)):
            if str(obj).startswith("http://www.wikidata.org/prop/direct/"):
                values.add(str(obj))
    return sorted(values)


def run_query(session: requests.Session, query: str, max_retries: int = 6, timeout: int = 60) -> list[dict]:
    params = {"query": query, "format": "json"}
    last_response = None
    for attempt in range(max_retries):
        response = session.get(SPARQL_ENDPOINT, params=params, timeout=timeout)
        last_response = response
        if response.status_code == 200:
            return response.json().get("results", {}).get("bindings", [])
        if response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(min(2 ** attempt, 30))
            continue
        response.raise_for_status()
    if last_response is not None:
        last_response.raise_for_status()
    return []


def expand_from_entities(session: requests.Session, qids: list[str], properties: list[str], per_chunk_limit: int, chunk_size: int) -> list[tuple[str, str, str, str]]:
    triples = []
    if not qids or not properties:
        return triples
    property_values = " ".join(f"<{p}>" for p in properties)
    for start in range(0, len(qids), chunk_size):
        chunk = qids[start:start + chunk_size]
        values = " ".join(f"<http://www.wikidata.org/entity/{qid}>" for qid in chunk)
        query = f"""
        SELECT ?s ?p ?o WHERE {{
          VALUES ?s {{ {values} }}
          VALUES ?p {{ {property_values} }}
          ?s ?p ?o .
        }}
        LIMIT {per_chunk_limit}
        """
        rows = run_query(session, query)
        for row in rows:
            triples.append((row["s"]["value"], row["p"]["value"], row["o"]["value"], row["o"]["type"]))
    return triples


def collect_shared_objects(triples: list[tuple[str, str, str, str]]) -> dict[str, list[str]]:
    shared = defaultdict(list)
    for _, p, o, o_type in triples:
        if o_type != "uri":
            continue
        if p not in DISCOVERY_PROPERTIES:
            continue
        qid = qid_from_uri(o)
        if qid:
            shared[p].append(qid)
    return {p: list(dict.fromkeys(values)) for p, values in shared.items()}


def discover_related_films(
    session: requests.Session,
    property_to_objects: dict[str, list[str]],
    known_film_qids: set[str],
    max_shared_objects: int,
    chunk_size: int,
    per_chunk_limit: int,
) -> list[str]:
    discovered = []
    seen = set(known_film_qids)
    for prop in DISCOVERY_PROPERTIES:
        objects = property_to_objects.get(prop, [])[:max_shared_objects]
        if not objects:
            continue
        for start in range(0, len(objects), chunk_size):
            chunk = objects[start:start + chunk_size]
            values = " ".join(f"<http://www.wikidata.org/entity/{qid}>" for qid in chunk)
            query = f"""
            SELECT DISTINCT ?film WHERE {{
              VALUES ?o {{ {values} }}
              ?film <{prop}> ?o .
              {FILM_INSTANCE_FILTER}
            }}
            LIMIT {per_chunk_limit}
            """
            try:
                rows = run_query(session, query)
            except Exception as exc:
                print(f"Discovery warning for {prop}: {exc}")
                continue
            for row in rows:
                qid = qid_from_uri(row["film"]["value"])
                if qid and qid not in seen:
                    seen.add(qid)
                    discovered.append(qid)
    return discovered


def discover_top_properties(
    session: requests.Session,
    qids: list[str],
    base_properties: list[str],
    sample_size: int,
    chunk_size: int,
    top_k: int,
) -> list[str]:
    if not qids:
        return base_properties
    counts = Counter()
    sample = list(dict.fromkeys(qids))[:sample_size]
    for start in range(0, len(sample), chunk_size):
        chunk = sample[start:start + chunk_size]
        values = " ".join(f"<http://www.wikidata.org/entity/{qid}>" for qid in chunk)
        query = f"""
        SELECT ?p (COUNT(*) AS ?count) WHERE {{
          VALUES ?film {{ {values} }}
          ?film ?p ?o .
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
        }}
        GROUP BY ?p
        ORDER BY DESC(?count)
        LIMIT {top_k}
        """
        try:
            rows = run_query(session, query)
        except Exception as exc:
            print(f"Property discovery warning: {exc}")
            continue
        for row in rows:
            prop = row["p"]["value"]
            try:
                count = int(row["count"]["value"])
            except Exception:
                count = 1
            counts[prop] += count
    ranked = [prop for prop, _ in counts.most_common(top_k)]
    merged = list(dict.fromkeys(base_properties + ranked))
    return merged[: max(len(base_properties), top_k)]


def add_triples(graph: Graph, triples: list[tuple[str, str, str, str]]) -> int:
    before = len(graph)
    for s, p, o, o_type in triples:
        subject = URIRef(s)
        predicate = URIRef(p)
        obj = URIRef(o) if o_type == "uri" else Literal(o)
        graph.add((subject, predicate, obj))
    return len(graph) - before


def compute_stats(graph: Graph) -> dict[str, int]:
    entities = set()
    relations = set()
    for s, p, o in graph:
        if isinstance(s, URIRef):
            entities.add(str(s))
        if isinstance(o, URIRef):
            entities.add(str(o))
        relations.add(str(p))
    return {
        "triples": len(graph),
        "entities": len(entities),
        "relations": len(relations),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expand the private graph with anchored and discovery-based Wikidata SPARQL queries.")
    parser.add_argument("--initial-graph", type=Path, default=DEFAULT_INITIAL_GRAPH)
    parser.add_argument("--entity-linking", type=Path, default=DEFAULT_ENTITY_LINKING)
    parser.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXPANDED_OUTPUT)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_OUTPUT)
    parser.add_argument("--min-confidence", type=float, default=0.45)
    parser.add_argument("--max-seed-entities", type=int, default=800)
    parser.add_argument("--per-chunk-limit", type=int, default=4000)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--max-shared-objects", type=int, default=250)
    parser.add_argument("--max-discovered-films", type=int, default=5000)
    parser.add_argument("--second-hop-film-limit", type=int, default=3000)
    parser.add_argument("--adaptive-property-sample", type=int, default=400)
    parser.add_argument("--adaptive-property-top-k", type=int, default=60)
    parser.add_argument("--two-hop", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph = Graph().parse(args.initial_graph)
    entity_df = pd.read_csv(args.entity_linking).fillna("")

    linked = entity_df[entity_df["external_uri"].astype(str) != ""].copy()
    if "confidence" in linked.columns:
        linked["confidence"] = pd.to_numeric(linked["confidence"], errors="coerce").fillna(0.0)
    else:
        linked["confidence"] = 0.0

    linked = linked[linked["confidence"] >= args.min_confidence]
    film_rows = linked[linked["entity_class"].astype(str) == "Film"].copy()
    other_rows = linked[linked["entity_class"].astype(str) != "Film"].copy()

    film_qids = [qid_from_uri(uri) for uri in film_rows["external_uri"].tolist()]
    film_qids = [qid for qid in film_qids if qid]
    other_qids = [qid_from_uri(uri) for uri in other_rows["external_uri"].tolist()]
    other_qids = [qid for qid in other_qids if qid]

    film_qids = list(dict.fromkeys(film_qids))[: args.max_seed_entities]
    remaining = max(0, args.max_seed_entities - len(film_qids))
    seed_qids = film_qids + list(dict.fromkeys(other_qids))[:remaining]

    properties = property_whitelist(args.alignment)
    session = requests.Session()
    session.headers.update({"User-Agent": args.user_agent, "Accept": "application/sparql-results+json"})

    first_hop = expand_from_entities(session, seed_qids, properties, args.per_chunk_limit, args.chunk_size)
    added_first = add_triples(graph, first_hop)
    print(f"Added {added_first} triples from first hop")
    time.sleep(args.sleep_seconds)

    shared_objects = collect_shared_objects(first_hop)
    discovered_films = discover_related_films(
        session,
        shared_objects,
        known_film_qids=set(seed_qids),
        max_shared_objects=args.max_shared_objects,
        chunk_size=max(4, min(args.chunk_size, 12)),
        per_chunk_limit=args.per_chunk_limit,
    )[: args.max_discovered_films]

    adaptive_properties = discover_top_properties(
        session,
        discovered_films if discovered_films else seed_qids,
        properties,
        sample_size=args.adaptive_property_sample,
        chunk_size=max(20, args.chunk_size * 4),
        top_k=args.adaptive_property_top_k,
    )
    print(f"Using {len(adaptive_properties)} properties after adaptive discovery")

    discovered_triples = expand_from_entities(
        session,
        discovered_films,
        adaptive_properties,
        args.per_chunk_limit,
        args.chunk_size,
    )
    added_discovered = add_triples(graph, discovered_triples)
    print(f"Added {added_discovered} triples from predicate-controlled discovery")
    time.sleep(args.sleep_seconds)

    if args.two_hop:
        second_hop_candidates = []
        for _, _, obj, obj_type in first_hop + discovered_triples:
            if obj_type != "uri":
                continue
            qid = qid_from_uri(obj)
            if qid:
                second_hop_candidates.append(qid)
        second_hop_candidates = list(dict.fromkeys(second_hop_candidates))[: args.second_hop_film_limit]
        second_hop = expand_from_entities(session, second_hop_candidates, adaptive_properties, args.per_chunk_limit, args.chunk_size)
        added_second = add_triples(graph, second_hop)
        print(f"Added {added_second} triples from second hop")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=args.output, format="nt")

    stats = compute_stats(graph)
    stats["seed_entities_used"] = len(seed_qids)
    stats["film_seed_entities_used"] = len(film_qids)
    stats["linked_films_total"] = int(len(set([qid for qid in film_qids if qid])))
    stats["property_whitelist_size"] = len(properties)
    stats["adaptive_property_count"] = len(adaptive_properties)
    stats["discovered_films"] = len(discovered_films)
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Saved expanded graph to {args.output}")
    print(f"Saved KB stats to {args.stats_output}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
