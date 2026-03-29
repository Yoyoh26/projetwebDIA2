from __future__ import annotations

import argparse
import csv
import json
import shutil
import traceback
from pathlib import Path

import owlready2
from owlready2 import Imp, Thing, get_ontology, onto_path, sync_reasoner, sync_reasoner_pellet

RULE_TEXT = "Person(?p), age(?p, ?a), greaterThan(?a, 60) -> OldPerson(?p)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SWRL reasoning on family.owl.")
    parser.add_argument("--input-owl", type=Path, default=Path("../family.owl"))
    parser.add_argument("--output-json", type=Path, default=Path("../kg_artifacts/swrl_old_person_results.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("../kg_artifacts/swrl_old_person_results.csv"))
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def first_value(values):
    if isinstance(values, list):
        return values[0] if values else None
    return values


def coerce_int(value):
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return None


def main() -> None:
    args = parse_args()

    owlready2.JAVA_EXE = r"C:\Program Files\Java\jdk-26\bin\java.exe"

    owl_path = args.input_owl.resolve()
    onto_path.append(str(owl_path.parent))
    onto = get_ontology(owl_path.name).load()

    with onto:
        person_cls = getattr(onto, "Person", Thing)
        old_person_cls = getattr(onto, "OldPerson", None)
        if old_person_cls is None:
            class OldPerson(person_cls):  # type: ignore[misc, valid-type]
                namespace = onto
            old_person_cls = OldPerson

        rule = Imp()
        rule.set_as_rule(RULE_TEXT)

    reasoner_used = None

    # First try Pellet, because the rule uses a data property comparison.
    try:
        sync_reasoner_pellet(
            [onto],
            infer_property_values=True,
            infer_data_property_values=True,
            debug=2,
        )
        reasoner_used = "Pellet"
    except Exception as exc:
        print("Pellet failed. Full exception below:")
        traceback.print_exc()

        # Fallback to HermiT for class inference only.
        try:
            with onto:
                sync_reasoner([onto])
            reasoner_used = "HermiT"
        except Exception:
            print("HermiT also failed. Full exception below:")
            traceback.print_exc()
            raise SystemExit("Both Pellet and HermiT failed.")

    results = []
    for individual in sorted(old_person_cls.instances(), key=lambda x: x.name):
        age_value = first_value(getattr(individual, "age", []))
        results.append(
            {
                "individual": individual.name,
                "age": coerce_int(age_value),
                "inferred_class": "OldPerson",
            }
        )

    ensure_parent(args.output_json)
    ensure_parent(args.output_csv)

    summary = {
        "rule": RULE_TEXT,
        "reasoner_used": reasoner_used,
        "count": len(results),
        "results": results,
    }
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["individual", "age", "inferred_class"])
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps({
        "rule": RULE_TEXT,
        "reasoner_used": reasoner_used,
        "inferred_old_person_count": len(results),
    }, indent=2))
    print(f"Saved JSON to {args.output_json}")
    print(f"Saved CSV to {args.output_csv}")


if __name__ == "__main__":
    main()