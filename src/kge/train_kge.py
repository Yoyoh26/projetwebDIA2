from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and analyze KGE models with PyKEEN.")
    parser.add_argument("--datasets-root", type=Path, default=Path("../data/kge"))
    parser.add_argument("--output-root", type=Path, default=Path("../kg_artifacts/kge_runs"))
    parser.add_argument("--models", nargs="+", default=["TransE", "ComplEx"])
    parser.add_argument("--dataset-sizes", nargs="+", default=["20k", "50k", "full"])
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--top-k-neighbors", type=int, default=10)
    return parser.parse_args()


def load_triples(path: Path) -> np.ndarray:
    df = pd.read_csv(path, sep="\t", header=None, names=["head", "relation", "tail"], dtype=str)
    return df[["head", "relation", "tail"]].values


def local_name(uri: str) -> str:
    token = uri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    return token.replace("_", " ")


def build_factory(dataset_dir: Path):
    try:
        from pykeen.triples import TriplesFactory
    except ImportError as exc:
        raise SystemExit("pykeen is required. Install it with: pip install pykeen") from exc

    train = load_triples(dataset_dir / "train.txt")
    valid = load_triples(dataset_dir / "valid.txt")
    test = load_triples(dataset_dir / "test.txt")

    training = TriplesFactory.from_labeled_triples(train)
    validation = TriplesFactory.from_labeled_triples(
        valid,
        entity_to_id=training.entity_to_id,
        relation_to_id=training.relation_to_id,
    )
    testing = TriplesFactory.from_labeled_triples(
        test,
        entity_to_id=training.entity_to_id,
        relation_to_id=training.relation_to_id,
    )
    return training, validation, testing


def run_pipeline(dataset_dir: Path, model_name: str, args: argparse.Namespace):
    try:
        from pykeen.pipeline import pipeline
    except ImportError as exc:
        raise SystemExit("pykeen is required. Install it with: pip install pykeen") from exc

    training, validation, testing = build_factory(dataset_dir)
    result = pipeline(
        training=training,
        validation=validation,
        testing=testing,
        model=model_name,
        training_kwargs={"num_epochs": args.epochs, "batch_size": args.batch_size},
        optimizer="Adam",
        optimizer_kwargs={"lr": args.learning_rate},
        evaluator_kwargs={"filtered": True},
        random_seed=args.random_seed,
        model_kwargs={"embedding_dim": args.embedding_dim},
        negative_sampler="basic",
        negative_sampler_kwargs={"num_negs_per_pos": 1},
        stopper="early",
        stopper_kwargs={"frequency": 5, "patience": 2, "relative_delta": 0.002},
    )
    return result, training


def extract_metric(metrics: dict, side: str, metric: str):
    value = metrics.get(side, {}).get("realistic", {}).get(metric)
    if isinstance(value, dict) and "avg" in value:
        return float(value["avg"])
    if value is None:
        return None
    return float(value)


def relation_behavior(train_path: Path) -> dict:
    df = pd.read_csv(train_path, sep="\t", header=None, names=["head", "relation", "tail"], dtype=str)
    triples = set(map(tuple, df.values.tolist()))
    by_relation = defaultdict(list)
    for head, relation, tail in triples:
        by_relation[relation].append((head, tail))

    symmetry = []
    for relation, pairs in by_relation.items():
        total = len(pairs)
        if total == 0:
            continue
        pair_set = set(pairs)
        mirrored = sum((tail, head) in pair_set for head, tail in pairs)
        symmetry.append(
            {
                "relation": relation,
                "label": local_name(relation),
                "symmetry_score": mirrored / total,
                "count": total,
            }
        )

    inverse_scores = []
    relation_items = list(by_relation.items())
    pair_cache = {rel: set(pairs) for rel, pairs in relation_items}
    for i, (r1, pairs1) in enumerate(relation_items):
        reversed_pairs1 = {(t, h) for h, t in pairs1}
        for r2, pairs2 in relation_items[i + 1:]:
            denom = min(len(reversed_pairs1), len(pairs2)) or 1
            score = len(reversed_pairs1 & pair_cache[r2]) / denom
            if score >= 0.2:
                inverse_scores.append(
                    {
                        "relation_1": r1,
                        "relation_2": r2,
                        "label_1": local_name(r1),
                        "label_2": local_name(r2),
                        "inverse_score": score,
                    }
                )

    return {
        "symmetric_relations": sorted(symmetry, key=lambda x: x["symmetry_score"], reverse=True)[:20],
        "inverse_candidates": sorted(inverse_scores, key=lambda x: x["inverse_score"], reverse=True)[:20],
    }


def save_neighbors(output_path: Path, model, training, labels_df: pd.DataFrame, top_k: int) -> None:
    entity_repr = model.entity_representations[0](indices=None).detach().cpu().numpy()
    id_to_entity = {idx: entity for entity, idx in training.entity_to_id.items()}
    entity_to_label = dict(zip(labels_df["entity"], labels_df["label"]))

    selected_entities = list(labels_df["entity"].head(5))
    sims = cosine_similarity(entity_repr)

    rows = []
    for entity in selected_entities:
        if entity not in training.entity_to_id:
            continue
        idx = training.entity_to_id[entity]
        neighbor_ids = np.argsort(-sims[idx])[1: top_k + 1]
        for rank, neighbor_idx in enumerate(neighbor_ids, start=1):
            neighbor_uri = id_to_entity[int(neighbor_idx)]
            rows.append(
                {
                    "entity": entity,
                    "entity_label": entity_to_label.get(entity, local_name(entity)),
                    "neighbor_rank": rank,
                    "neighbor": neighbor_uri,
                    "neighbor_label": entity_to_label.get(neighbor_uri, local_name(neighbor_uri)),
                    "cosine_similarity": float(sims[idx, neighbor_idx]),
                }
            )

    pd.DataFrame(rows).to_csv(output_path, index=False)


def save_tsne_plot(output_path: Path, model, training, classes_df: pd.DataFrame, max_points: int = 2500) -> None:
    entity_repr = model.entity_representations[0](indices=None).detach().cpu().numpy()
    id_to_entity = {idx: entity for entity, idx in training.entity_to_id.items()}
    class_map = dict(zip(classes_df["entity"], classes_df["class_label"]))

    uris = [id_to_entity[idx] for idx in range(len(id_to_entity))]
    labels = [class_map.get(uri, "Unknown") for uri in uris]

    if len(uris) > max_points:
        step = max(1, len(uris) // max_points)
        entity_repr = entity_repr[::step]
        labels = labels[::step]

    coords = TSNE(
        n_components=2,
        init="random",
        learning_rate="auto",
        perplexity=min(30, max(5, len(labels) // 20)),
        random_state=42,
    ).fit_transform(entity_repr)

    frame = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "class_label": labels})
    keep_classes = frame["class_label"].value_counts().head(8).index.tolist()
    frame["class_group"] = frame["class_label"].where(frame["class_label"].isin(keep_classes), "Other")

    plt.figure(figsize=(10, 7))
    for class_group, subset in frame.groupby("class_group"):
        plt.scatter(subset["x"], subset["y"], s=10, alpha=0.7, label=class_group)
    plt.title("t-SNE of entity embeddings")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    trained_results = {}

    for dataset_name in args.dataset_sizes:
        dataset_dir = args.datasets_root / dataset_name
        if not dataset_dir.exists():
            print(f"Skipping missing dataset: {dataset_name}")
            continue

        for model_name in args.models:
            run_dir = args.output_root / dataset_name / model_name
            run_dir.mkdir(parents=True, exist_ok=True)

            print(f"Training {model_name} on {dataset_name}")
            result, training = run_pipeline(dataset_dir, model_name, args)
            result.save_to_directory(run_dir)

            metrics = result.metric_results.to_dict()
            (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

            row = {
                "dataset": dataset_name,
                "model": model_name,
                "mrr": extract_metric(metrics, "both", "inverse_harmonic_mean_rank"),
                "hits_at_1": extract_metric(metrics, "both", "hits_at_1"),
                "hits_at_3": extract_metric(metrics, "both", "hits_at_3"),
                "hits_at_10": extract_metric(metrics, "both", "hits_at_10"),
                "head_mrr": extract_metric(metrics, "head", "inverse_harmonic_mean_rank"),
                "tail_mrr": extract_metric(metrics, "tail", "inverse_harmonic_mean_rank"),
            }
            summary_rows.append(row)
            trained_results[(dataset_name, model_name)] = (result, training)

            relation_report = relation_behavior(dataset_dir / "train.txt")
            (run_dir / "relation_behavior.json").write_text(json.dumps(relation_report, indent=2), encoding="utf-8")

    if not summary_rows:
        raise SystemExit("No training runs were executed.")

    summary_df = pd.DataFrame(summary_rows).sort_values(["dataset", "mrr"], ascending=[True, False])
    summary_df.to_csv(args.output_root / "metrics_summary.csv", index=False)
    print(summary_df)

    full_runs = summary_df[summary_df["dataset"] == "full"]
    if not full_runs.empty:
        best_model_name = full_runs.sort_values("mrr", ascending=False).iloc[0]["model"]
        result, training = trained_results[("full", best_model_name)]
        labels_df = pd.read_csv(args.datasets_root / "full" / "entity_labels.csv")
        classes_df = pd.read_csv(args.datasets_root / "full" / "entity_classes.csv")

        save_neighbors(
            args.output_root / "full" / best_model_name / "nearest_neighbors.csv",
            result.model,
            training,
            labels_df,
            top_k=args.top_k_neighbors,
        )
        save_tsne_plot(
            args.output_root / "full" / best_model_name / "tsne_entities.png",
            result.model,
            training,
            classes_df,
        )
        print(f"Best full-dataset model: {best_model_name}")


if __name__ == "__main__":
    main()
