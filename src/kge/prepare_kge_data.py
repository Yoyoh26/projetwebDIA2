from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple
from urllib.parse import unquote

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

Triple = Tuple[str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare KGE datasets from an RDF graph.")
    parser.add_argument("--input-graph", type=Path, default=Path("../kg_artifacts/expanded.nt"))
    parser.add_argument("--output-root", type=Path, default=Path("../data/kge"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-largest-component", action="store_true")
    parser.add_argument("--no-keep-largest-component", dest="keep_largest_component", action="store_false")
    parser.set_defaults(keep_largest_component=True)
    parser.add_argument("--sizes", nargs="+", default=["20000", "50000", "full"])
    return parser.parse_args()


def guess_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".nt":
        return "nt"
    if suffix in {".ttl", ".turtle"}:
        return "turtle"
    if suffix in {".owl", ".rdf", ".xml"}:
        return "xml"
    return "nt"


def load_graph(path: Path) -> Graph:
    graph = Graph()
    graph.parse(path, format=guess_format(path))
    return graph


def local_name(uri: str) -> str:
    token = uri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    return unquote(token).replace("_", " ")


def extract_uri_triples(graph: Graph) -> Tuple[List[Triple], Dict[str, str], Dict[str, str]]:
    triples: Set[Triple] = set()
    entity_labels: Dict[str, str] = {}
    entity_classes: Dict[str, str] = {}

    for s, p, o in graph:
        if not isinstance(s, URIRef) or not isinstance(p, URIRef) or not isinstance(o, URIRef):
            continue
        triple = (str(s), str(p), str(o))
        triples.add(triple)

        entity_labels.setdefault(str(s), local_name(str(s)))
        entity_labels.setdefault(str(o), local_name(str(o)))

        if p == RDF.type:
            entity_classes[str(s)] = local_name(str(o))

    return list(triples), entity_labels, entity_classes


def build_adjacency(triples: Sequence[Triple]) -> Dict[str, Set[str]]:
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for s, _, o in triples:
        adjacency[s].add(o)
        adjacency[o].add(s)
    return adjacency


def largest_component_entities(triples: Sequence[Triple]) -> Set[str]:
    adjacency = build_adjacency(triples)
    seen: Set[str] = set()
    best: Set[str] = set()

    for node in adjacency:
        if node in seen:
            continue
        queue = deque([node])
        component: Set[str] = {node}
        seen.add(node)

        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)

        if len(component) > len(best):
            best = component

    return best


def filter_to_entities(triples: Sequence[Triple], entities: Set[str]) -> List[Triple]:
    return [triple for triple in triples if triple[0] in entities and triple[2] in entities]


def sample_connected_triples(triples: Sequence[Triple], target_size: int, seed: int) -> List[Triple]:
    triples = list(triples)
    if target_size >= len(triples):
        return list(triples)

    rng = random.Random(seed)
    rng.shuffle(triples)

    entity_to_triples: Dict[str, List[Triple]] = defaultdict(list)
    for triple in triples:
        s, _, o = triple
        entity_to_triples[s].append(triple)
        entity_to_triples[o].append(triple)

    selected: List[Triple] = []
    selected_set: Set[Triple] = set()
    frontier_entities: deque[str] = deque()

    start = triples[0]
    selected.append(start)
    selected_set.add(start)
    frontier_entities.extend([start[0], start[2]])
    seen_entities = {start[0], start[2]}

    while frontier_entities and len(selected) < target_size:
        entity = frontier_entities.popleft()
        candidates = entity_to_triples.get(entity, [])
        rng.shuffle(candidates)
        for triple in candidates:
            if triple in selected_set:
                continue
            selected.append(triple)
            selected_set.add(triple)
            for node in (triple[0], triple[2]):
                if node not in seen_entities:
                    seen_entities.add(node)
                    frontier_entities.append(node)
            if len(selected) >= target_size:
                break

    if len(selected) < target_size:
        # Fill with triples attached to already-seen entities first.
        connected_fill = [
            triple for triple in triples
            if triple not in selected_set and (triple[0] in seen_entities or triple[2] in seen_entities)
        ]
        rng.shuffle(connected_fill)
        for triple in connected_fill:
            selected.append(triple)
            selected_set.add(triple)
            seen_entities.update([triple[0], triple[2]])
            if len(selected) >= target_size:
                break

    if len(selected) < target_size:
        for triple in triples:
            if triple in selected_set:
                continue
            selected.append(triple)
            selected_set.add(triple)
            if len(selected) >= target_size:
                break

    return selected


def split_triples(
    triples: Sequence[Triple],
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Triple], List[Triple], List[Triple]]:
    triples = list(triples)
    rng = random.Random(seed)
    rng.shuffle(triples)

    target_train = int(len(triples) * train_ratio)
    target_valid = int(len(triples) * valid_ratio)
    target_test = len(triples) - target_train - target_valid

    # Count entity frequency to identify singleton-supporting triples that must stay in train.
    entity_freq = Counter()
    for s, _, o in triples:
        entity_freq[s] += 1
        entity_freq[o] += 1

    essential_train: List[Triple] = []
    non_essential: List[Triple] = []
    train_entities: Set[str] = set()
    for triple in triples:
        s, _, o = triple
        if entity_freq[s] == 1 or entity_freq[o] == 1:
            essential_train.append(triple)
            train_entities.update([s, o])
        else:
            non_essential.append(triple)

    # Ensure all remaining entities appear in train at least once, while trying not to overshoot too much.
    uncovered = ({s for s, _, _ in triples} | {o for _, _, o in triples}) - train_entities
    extra_train: List[Triple] = []
    for triple in non_essential:
        s, _, o = triple
        if s in uncovered or o in uncovered:
            extra_train.append(triple)
            train_entities.update([s, o])
            uncovered.discard(s)
            uncovered.discard(o)

    train_set = set(essential_train) | set(extra_train)
    train: List[Triple] = essential_train + [t for t in extra_train if t not in set(essential_train)]
    remaining = [t for t in non_essential if t not in train_set]

    valid: List[Triple] = []
    test: List[Triple] = []

    covered_remaining = [t for t in remaining if t[0] in train_entities and t[2] in train_entities]
    other_remaining = [t for t in remaining if t not in set(covered_remaining)]
    rng.shuffle(covered_remaining)
    rng.shuffle(other_remaining)

    for triple in covered_remaining:
        if len(valid) < target_valid:
            valid.append(triple)
        elif len(test) < target_test:
            test.append(triple)
        elif len(train) < target_train:
            train.append(triple)
        else:
            train.append(triple)

    # Any triple introducing unseen entities must go to train.
    for triple in other_remaining:
        train.append(triple)
        train_entities.update([triple[0], triple[2]])

    # Final safety: if valid/test are empty but there are enough covered train triples, move some out of train
    # while preserving entity coverage.
    if not valid or not test:
        train_counts = Counter()
        for s, _, o in train:
            train_counts[s] += 1
            train_counts[o] += 1
        movable = []
        for triple in train:
            s, _, o = triple
            if train_counts[s] > 1 and train_counts[o] > 1:
                movable.append(triple)
        rng.shuffle(movable)
        while len(valid) < max(1, target_valid) and movable:
            triple = movable.pop()
            train.remove(triple)
            valid.append(triple)
            train_counts[triple[0]] -= 1
            train_counts[triple[2]] -= 1
        while len(test) < max(1, target_test) and movable:
            triple = movable.pop()
            train.remove(triple)
            test.append(triple)
            train_counts[triple[0]] -= 1
            train_counts[triple[2]] -= 1

    return train, valid, test


def write_triples(path: Path, triples: Sequence[Triple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for triple in triples:
            handle.write("\t".join(triple) + "\n")


def write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_stats(name: str, triples: Sequence[Triple], train: Sequence[Triple], valid: Sequence[Triple], test: Sequence[Triple]) -> dict:
    entities = {s for s, _, _ in triples} | {o for _, _, o in triples}
    relations = {p for _, p, _ in triples}
    train_entities = {s for s, _, _ in train} | {o for _, _, o in train}
    return {
        "dataset": name,
        "triples": len(triples),
        "train_triples": len(train),
        "valid_triples": len(valid),
        "test_triples": len(test),
        "entities": len(entities),
        "relations": len(relations),
        "entities_only_outside_train": len(entities - train_entities),
    }


def main() -> None:
    args = parse_args()
    graph = load_graph(args.input_graph)

    triples, entity_labels, entity_classes = extract_uri_triples(graph)
    print(f"Loaded {len(triples)} URI triples")

    if args.keep_largest_component:
        component_entities = largest_component_entities(triples)
        triples = filter_to_entities(triples, component_entities)
        print(f"Kept largest connected component with {len(component_entities)} entities and {len(triples)} triples")

    triples = sorted(set(triples))
    full_count = len(triples)

    sizes: List[Tuple[str, int]] = []
    for size in args.sizes:
        if size.lower() == "full":
            sizes.append(("full", full_count))
        else:
            value = int(size)
            if value <= full_count:
                label = f"{value // 1000}k" if value % 1000 == 0 else str(value)
                sizes.append((label, value))

    args.output_root.mkdir(parents=True, exist_ok=True)

    for index, (name, size) in enumerate(sizes):
        dataset_triples = sample_connected_triples(triples, size, seed=args.seed + index)
        train, valid, test = split_triples(dataset_triples, seed=args.seed + index)

        dataset_dir = args.output_root / name
        write_triples(dataset_dir / "train.txt", train)
        write_triples(dataset_dir / "valid.txt", valid)
        write_triples(dataset_dir / "test.txt", test)
        write_triples(dataset_dir / "all_triples.txt", dataset_triples)

        dataset_entities = {s for s, _, _ in dataset_triples} | {o for _, _, o in dataset_triples}
        write_csv(
            dataset_dir / "entity_labels.csv",
            ({"entity": entity, "label": entity_labels.get(entity, local_name(entity))} for entity in sorted(dataset_entities)),
            ["entity", "label"],
        )
        write_csv(
            dataset_dir / "entity_classes.csv",
            ({"entity": entity, "class_label": entity_classes.get(entity, "Unknown")} for entity in sorted(dataset_entities)),
            ["entity", "class_label"],
        )
        relation_counts = Counter(p for _, p, _ in dataset_triples)
        write_csv(
            dataset_dir / "relation_stats.csv",
            ({"relation": relation, "count": count, "label": local_name(relation)} for relation, count in relation_counts.most_common()),
            ["relation", "count", "label"],
        )

        stats = build_stats(name, dataset_triples, train, valid, test)
        (dataset_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(json.dumps(stats, indent=2))

    print(f"Prepared KGE datasets in {args.output_root}")


if __name__ == "__main__":
    main()
