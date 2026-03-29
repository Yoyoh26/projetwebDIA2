#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import spacy

DEFAULT_INPUT = Path("data/crawler_output.jsonl")
DEFAULT_ENTITIES_OUTPUT = Path("data/extracted_knowledge.csv")
DEFAULT_RELATIONS_OUTPUT = Path("data/candidate_relations.csv")


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def clean_entity_text(text: str) -> str:
    return " ".join(text.split()).strip()


def extract_entities(records: list[dict], model_name: str, batch_size: int) -> list[dict]:
    nlp = spacy.load(model_name)
    docs = nlp.pipe((row["text"] for row in records), batch_size=batch_size)

    rows: list[dict] = []
    allowed_labels = {"PERSON", "ORG", "GPE", "DATE", "WORK_OF_ART"}

    for record, doc in zip(records, docs):
        seen = set()
        for sent_id, sent in enumerate(doc.sents):
            for ent in sent.ents:
                entity_text = clean_entity_text(ent.text)
                if not entity_text or ent.label_ not in allowed_labels:
                    continue
                key = (entity_text, ent.label_, sent_id)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "source_url": record["source_url"],
                        "page_title": record["title"],
                        "sentence_id": sent_id,
                        "entity": entity_text,
                        "entity_type": ent.label_,
                        "sentence": sent.text.strip(),
                    }
                )
    return rows


def entity_for_token(sent, token):
    for ent in sent.ents:
        if ent.start <= token.i < ent.end:
            return ent
    return None


def extract_relations(records: list[dict], model_name: str, batch_size: int) -> list[dict]:
    nlp = spacy.load(model_name)
    docs = nlp.pipe((row["text"] for row in records), batch_size=batch_size)

    subject_deps = {"nsubj", "nsubjpass", "csubj"}
    object_deps = {"dobj", "obj", "attr", "pobj", "dative", "obl"}

    rows: list[dict] = []
    for record, doc in zip(records, docs):
        for sent_id, sent in enumerate(doc.sents):
            for token in sent:
                if token.pos_ not in {"VERB", "AUX"}:
                    continue
                subjects = []
                objects = []
                for child in token.children:
                    ent = entity_for_token(sent, child)
                    if not ent:
                        continue
                    if child.dep_ in subject_deps:
                        subjects.append(ent)
                    elif child.dep_ in object_deps:
                        objects.append(ent)

                for subj in subjects:
                    for obj in objects:
                        if subj.text == obj.text:
                            continue
                        rows.append(
                            {
                                "source_url": record["source_url"],
                                "page_title": record["title"],
                                "sentence_id": sent_id,
                                "subject": clean_entity_text(subj.text),
                                "relation": token.lemma_.lower(),
                                "object": clean_entity_text(obj.text),
                                "sentence": sent.text.strip(),
                            }
                        )
    return rows


def save_csv(rows: list[dict], output_path: Path, fallback_columns: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=fallback_columns)
    df.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract entities and candidate relations from crawler output.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--entities-output", type=Path, default=DEFAULT_ENTITIES_OUTPUT)
    parser.add_argument("--relations-output", type=Path, default=DEFAULT_RELATIONS_OUTPUT)
    parser.add_argument("--model", type=str, default="en_core_web_sm")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.input)
    entity_rows = extract_entities(records, args.model, args.batch_size)
    relation_rows = extract_relations(records, args.model, args.batch_size)
    save_csv(
        entity_rows,
        args.entities_output,
        ["source_url", "page_title", "sentence_id", "entity", "entity_type", "sentence"],
    )
    save_csv(
        relation_rows,
        args.relations_output,
        ["source_url", "page_title", "sentence_id", "subject", "relation", "object", "sentence"],
    )
    print(f"Saved entities to {args.entities_output}")
    print(f"Saved candidate relations to {args.relations_output}")


if __name__ == "__main__":
    main()
