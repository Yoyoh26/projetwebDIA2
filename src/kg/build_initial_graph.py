#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, URIRef
from rdflib.namespace import XSD

DEFAULT_RELATIONS_INPUT = Path("data/candidate_relations.csv")
DEFAULT_ENTITIES_INPUT = Path("data/extracted_knowledge.csv")
DEFAULT_GRAPH_OUTPUT = Path("kg_artifacts/initial_graph.ttl")
DEFAULT_ONTOLOGY_OUTPUT = Path("kg_artifacts/ontology.ttl")
DEFAULT_STATS_OUTPUT = Path("kg_artifacts/initial_graph_stats.json")
BASE_NS = "http://example.org/filmkg/"

CLASS_MAP = {
    "PERSON": "Person",
    "ORG": "Organization",
    "GPE": "Place",
    "WORK_OF_ART": "CreativeWork",
    "DATE": "DateMention",
}

DATE_PATTERNS = [
    re.compile(r"^\d{4}$"),
    re.compile(r"^[A-Z][a-z]+\s+\d{1,2},\s+\d{4}$"),
    re.compile(r"^[A-Z][a-z]+\s+\d{4}$"),
]

CANONICAL_PROPERTIES = {
    "directedBy": ("Film", "Person", False),
    "writtenBy": ("Film", "Person", False),
    "screenplayBy": ("Film", "Person", False),
    "starring": ("Film", "Person", False),
    "producedBy": ("Film", "Person", False),
    "distributedBy": ("Film", "Organization", False),
    "productionCompany": ("Film", "Organization", False),
    "releaseDate": ("Film", "DateMention", True),
    "countryOfOrigin": ("Film", "Place", False),
    "originalLanguage": ("Film", "Entity", False),
    "genre": ("Film", "Entity", False),
    "filmingLocation": ("Film", "Place", False),
    "narrativeLocation": ("Film", "Place", False),
    "basedOn": ("Film", "CreativeWork", False),
    "musicBy": ("Film", "Person", False),
    "editedBy": ("Film", "Person", False),
    "cinematographyBy": ("Film", "Person", False),
    "awardReceived": ("Entity", "Entity", False),
    "follows": ("CreativeWork", "CreativeWork", False),
    "followedBy": ("CreativeWork", "CreativeWork", False),
}


def slugify(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", " ", str(text))
    parts = [p for p in text.strip().split() if p]
    return "_".join(parts[:20]) or "unnamed"


def is_date_like(text: str) -> bool:
    value = str(text).strip()
    return any(pattern.match(value) for pattern in DATE_PATTERNS)


def literal_for_date(text: str) -> Literal:
    value = str(text).strip()
    if re.fullmatch(r"\d{4}", value):
        return Literal(value, datatype=XSD.gYear)
    return Literal(value)


def entity_uri(kg: Namespace, label: str) -> URIRef:
    return URIRef(str(kg) + "entity/" + slugify(label))


def predicate_uri(kg: Namespace, name: str) -> URIRef:
    return URIRef(str(kg) + "relation/" + name)


def infer_entity_types(entities_df: pd.DataFrame) -> dict[str, str]:
    type_map: dict[str, str] = {}
    if entities_df.empty:
        return type_map
    grouped = (
        entities_df.dropna(subset=["entity", "entity_type"])
        .groupby(["entity", "entity_type"])
        .size()
        .reset_index(name="count")
        .sort_values(["entity", "count"], ascending=[True, False])
    )
    for entity, frame in grouped.groupby("entity"):
        type_map[str(entity)] = str(frame.iloc[0]["entity_type"])
    return type_map


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def infer_canonical_relation(raw_relation: str, subject_type: str | None, object_type: str | None, object_label: str) -> str | None:
    rel = normalize_text(raw_relation).lower()

    if any(k in rel for k in ["direct", "helmed"]):
        return "directedBy"
    if any(k in rel for k in ["screenplay", "script"]):
        return "screenplayBy"
    if any(k in rel for k in ["write", "written", "author"]):
        return "writtenBy"
    if any(k in rel for k in ["star", "cast", "feature", "portray"]):
        return "starring"
    if any(k in rel for k in ["produce", "producer"]):
        return "producedBy"
    if any(k in rel for k in ["distribut", "release by"]):
        return "distributedBy"
    if any(k in rel for k in ["production company", "studio"]):
        return "productionCompany"
    if any(k in rel for k in ["release", "premier", "debut"]) and (object_type == "DATE" or is_date_like(object_label)):
        return "releaseDate"
    if any(k in rel for k in ["country", "origin", "nationality"]) and object_type == "GPE":
        return "countryOfOrigin"
    if any(k in rel for k in ["language", "spoken language"]):
        return "originalLanguage"
    if "genre" in rel:
        return "genre"
    if any(k in rel for k in ["film", "shot", "filmed"]) and object_type == "GPE":
        return "filmingLocation"
    if any(k in rel for k in ["set", "located", "takes place", "place"]) and object_type == "GPE":
        return "narrativeLocation"
    if any(k in rel for k in ["based", "adapt"]):
        return "basedOn"
    if any(k in rel for k in ["music", "score", "soundtrack", "compos"]):
        return "musicBy"
    if "edit" in rel:
        return "editedBy"
    if any(k in rel for k in ["cinematograph", "photograph", "camera"]):
        return "cinematographyBy"
    if any(k in rel for k in ["award", "won"]):
        return "awardReceived"
    if "followed by" in rel or "sequel" in rel:
        return "followedBy"
    if "follows" in rel or "prequel" in rel:
        return "follows"

    if subject_type == "WORK_OF_ART" and object_type == "PERSON":
        return "starring"
    if subject_type == "WORK_OF_ART" and object_type == "ORG":
        return "productionCompany"
    if subject_type == "WORK_OF_ART" and object_type == "GPE":
        return "narrativeLocation"
    if subject_type == "WORK_OF_ART" and (object_type == "DATE" or is_date_like(object_label)):
        return "releaseDate"
    return None


def normalize_relations(relations_df: pd.DataFrame, entity_type_map: dict[str, str], min_support: int) -> pd.DataFrame:
    df = relations_df.copy()
    df = df.dropna(subset=["subject", "relation", "object"])
    for column in ["subject", "relation", "object"]:
        df[column] = df[column].map(normalize_text)
    df = df[(df["subject"] != "") & (df["object"] != "") & (df["relation"] != "")]
    df = df[df["subject"].str.lower() != df["object"].str.lower()]
    df["subject_type"] = df["subject"].map(entity_type_map)
    df["object_type"] = df["object"].map(entity_type_map)
    df["canonical_relation"] = df.apply(
        lambda row: infer_canonical_relation(
            row["relation"],
            row["subject_type"],
            row["object_type"],
            row["object"],
        ),
        axis=1,
    )
    df = df.dropna(subset=["canonical_relation"])
    support = (
        df.groupby(["subject", "canonical_relation", "object"]).size().reset_index(name="support")
    )
    df = df.merge(support, on=["subject", "canonical_relation", "object"], how="left")
    df = df[df["support"] >= min_support]
    df = df.drop_duplicates(subset=["subject", "canonical_relation", "object"])
    return df


def add_entity_metadata(graph: Graph, node: URIRef, label: str, entity_type: str | None, kg: Namespace) -> None:
    graph.add((node, RDFS.label, Literal(label)))
    class_name = CLASS_MAP.get(entity_type or "", "Entity")
    if class_name == "CreativeWork":
        graph.add((node, RDF.type, URIRef(str(kg) + "Film")))
    else:
        graph.add((node, RDF.type, URIRef(str(kg) + class_name)))


def create_ontology(kg: Namespace) -> Graph:
    g = Graph()
    g.bind("kg", kg)
    g.bind("rdf", RDF)
    g.bind("rdfs", RDFS)
    g.bind("owl", OWL)
    g.bind("xsd", XSD)

    class_defs = {
        "Entity": None,
        "CreativeWork": "Entity",
        "Film": "CreativeWork",
        "Person": "Entity",
        "Organization": "Entity",
        "Place": "Entity",
        "DateMention": "Entity",
    }
    for class_name, parent in class_defs.items():
        cls = URIRef(str(kg) + class_name)
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.label, Literal(class_name)))
        if parent:
            g.add((cls, RDFS.subClassOf, URIRef(str(kg) + parent)))

    for relation_name, (domain_cls, range_cls, is_literal) in CANONICAL_PROPERTIES.items():
        pred = predicate_uri(kg, relation_name)
        g.add((pred, RDF.type, OWL.DatatypeProperty if is_literal else OWL.ObjectProperty))
        g.add((pred, RDFS.label, Literal(relation_name)))
        g.add((pred, RDFS.domain, URIRef(str(kg) + domain_cls)))
        if is_literal:
            g.add((pred, RDFS.range, XSD.string))
        else:
            g.add((pred, RDFS.range, URIRef(str(kg) + range_cls)))
    return g


def compute_stats(graph: Graph) -> dict[str, int]:
    entities = set()
    relations = set()
    for s, p, o in graph:
        if p in {RDFS.label, RDF.type}:
            continue
        relations.add(str(p))
        if isinstance(s, URIRef):
            entities.add(str(s))
        if isinstance(o, URIRef):
            entities.add(str(o))
    return {
        "triples": len(graph),
        "entities": len(entities),
        "relations": len(relations),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a cleaner initial RDF graph and ontology from Lab 1 CSV files.")
    parser.add_argument("--relations-input", type=Path, default=DEFAULT_RELATIONS_INPUT)
    parser.add_argument("--entities-input", type=Path, default=DEFAULT_ENTITIES_INPUT)
    parser.add_argument("--graph-output", type=Path, default=DEFAULT_GRAPH_OUTPUT)
    parser.add_argument("--ontology-output", type=Path, default=DEFAULT_ONTOLOGY_OUTPUT)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_OUTPUT)
    parser.add_argument("--namespace", type=str, default=BASE_NS)
    parser.add_argument("--min-support", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    relations_df = pd.read_csv(args.relations_input)
    entities_df = pd.read_csv(args.entities_input)

    entity_type_map = infer_entity_types(entities_df)
    cleaned = normalize_relations(relations_df, entity_type_map, args.min_support)

    kg = Namespace(args.namespace)
    graph = Graph()
    graph.bind("kg", kg)
    graph.bind("rdf", RDF)
    graph.bind("rdfs", RDFS)
    graph.bind("owl", OWL)

    for row in cleaned.itertuples(index=False):
        subject_label = str(row.subject)
        object_label = str(row.object)
        relation_name = str(row.canonical_relation)
        subject_type = entity_type_map.get(subject_label)
        object_type = entity_type_map.get(object_label)

        s = entity_uri(kg, subject_label)
        p = predicate_uri(kg, relation_name)
        add_entity_metadata(graph, s, subject_label, subject_type, kg)
        graph.add((p, RDFS.label, Literal(relation_name)))

        if relation_name == "releaseDate" or object_type == "DATE" or is_date_like(object_label):
            graph.add((s, p, literal_for_date(object_label)))
        else:
            o = entity_uri(kg, object_label)
            add_entity_metadata(graph, o, object_label, object_type, kg)
            graph.add((s, p, o))

    ontology = create_ontology(kg)

    args.graph_output.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=args.graph_output, format="turtle")
    ontology.serialize(destination=args.ontology_output, format="turtle")
    stats = compute_stats(graph)
    args.stats_output.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Saved initial graph to {args.graph_output}")
    print(f"Saved ontology to {args.ontology_output}")
    print(f"Saved initial graph stats to {args.stats_output}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
