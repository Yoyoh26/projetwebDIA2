# Film Knowledge Graph Project

This repository contains a complete end-to-end project for the **Web Mining & Semantics** course. The pipeline covers:

1. **Lab 1 — Web acquisition and information extraction**
2. **Lab 4 — Knowledge base construction, alignment, and expansion**
3. **Lab 5 — SWRL reasoning and Knowledge Graph Embeddings (KGE)**
4. **Lab 6 — RAG over RDF/SPARQL with a local LLM and a web UI**

The domain chosen for the project is **films**. The final system starts from Wikipedia pages, extracts entities and candidate relations, constructs a private RDF knowledge graph, aligns and expands it with Wikidata, trains embedding models, and finally exposes the graph through a local RAG interface that translates natural language questions into SPARQL.

## Repository structure

```text
src/
├─ crawl/      # Wikipedia seed collection and crawling
├─ ie/         # NER and candidate relation extraction
├─ kg/         # RDF construction, entity linking, predicate alignment, expansion
├─ reason/     # SWRL reasoning on family.owl
├─ kge/        # KGE preparation and training
└─ rag/        # SPARQL-generation RAG engine, CLI and web UI

notebooks/     # One notebook per lab
kg_artifacts/  # RDF files, stats, KGE outputs, SWRL and RAG results
data/          # Crawl outputs, IE outputs, KGE datasets, RAG evaluation questions
```

## Environment

- Python **3.10+** recommended
- Java **21+** recommended for Owlready2/Pellet reasoning
- Ollama installed locally for the RAG component

Install Python packages:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Lab 1 — Crawl and IE

Main outputs:
- `data/crawler_output.jsonl`
- `data/extracted_knowledge.csv`
- `data/candidate_relations.csv`

Typical commands:

```bash
python src/crawl/wiki_seed_collector.py --max-pages 1000
python src/crawl/wiki_crawler.py --input data/seed_pages.csv --output data/crawler_output.jsonl --min-words 10 --batch-size 1 --sleep-seconds 0.5
python src/ie/extract_knowledge.py --input data/crawler_output.jsonl --entities-output data/extracted_knowledge.csv --relations-output data/candidate_relations.csv --model en_core_web_sm --batch-size 8
```

## Lab 4 — KB construction, alignment and expansion

Main outputs:
- `kg_artifacts/initial_graph.ttl`
- `kg_artifacts/ontology.ttl`
- `kg_artifacts/entity_linking.csv`
- `kg_artifacts/alignment.ttl`
- `kg_artifacts/expanded.nt`
- `kg_artifacts/kb_stats.json`

Typical commands:

```bash
python src/kg/build_initial_graph.py
python src/kg/link_entities.py --graph-input kg_artifacts/initial_graph.ttl --crawler-input data/crawler_output.jsonl --output kg_artifacts/entity_linking.csv --min-confidence 0.45
python src/kg/align_predicates.py
python src/kg/expand_kb.py --initial-graph kg_artifacts/initial_graph.ttl --entity-linking kg_artifacts/entity_linking.csv --alignment kg_artifacts/alignment.ttl --output kg_artifacts/expanded.nt --stats-output kg_artifacts/kb_stats.json --min-confidence 0.45 --max-seed-entities 500 --chunk-size 8 --per-chunk-limit 2500 --max-shared-objects 150 --max-discovered-films 3500 --second-hop-film-limit 1800 --adaptive-property-sample 300 --adaptive-property-top-k 60 --two-hop
```

## Lab 5 — SWRL + KGE

SWRL:

```bash
python src/reason/swrl_reasoning.py --input-owl family.owl --output-json kg_artifacts/swrl_old_person_results.json --output-csv kg_artifacts/swrl_old_person_results.csv
```

KGE preparation:

```bash
python src/kge/prepare_kge_data.py --input-graph kg_artifacts/expanded.nt --output-root data/kge --keep-largest-component --sizes 20000 50000 full
```

KGE training:

```bash
python src/kge/train_kge.py --datasets-root data/kge --output-root kg_artifacts/kge_runs --models TransE ComplEx --dataset-sizes 20k 50k full --embedding-dim 100 --epochs 20 --batch-size 1024 --learning-rate 0.001
```

## Lab 6 — RAG with a local LLM

Start Ollama first:

```bash
ollama serve
```

Then pull and use a local model, for example:

```bash
ollama pull qwen2.5:7b-instruct
```

CLI mode:

```bash
python src/rag/lab_rag_sparql_gen.py --graph-path kg_artifacts/expanded.nt --model qwen2.5:7b-instruct
```

Web UI:

```bash
python src/rag/web_ui.py --graph-path kg_artifacts/expanded.nt --model qwen2.5:7b-instruct --host 127.0.0.1 --port 7860
```

Then open `http://127.0.0.1:7860/`.

Evaluation:

```bash
python src/rag/evaluate_rag.py --graph-path kg_artifacts/expanded.nt --questions-json data/rag_eval_questions.json --output-json kg_artifacts/rag_eval_results.json --output-csv kg_artifacts/rag_eval_results.csv --model qwen2.5:7b-instruct
```

## Reproducibility notes

- The crawler uses the MediaWiki API and a respectful request rate.
- The final expanded graph is stored in N-Triples format.
- For KGE, URI-only triples are filtered and the largest connected component is used.
- Owlready2 reasoning requires a recent Java installation; if needed, set `owlready2.JAVA_EXE` explicitly to the JDK path.
- The RAG module is sensitive to prompt design. The final version uses a compact film-oriented schema summary, explicit mappings such as `wdt:P31 = instance of` and `wd:Q11424 = film`, and canonical SPARQL patterns.

## Main final results

- Initial RDF graph: **232 triples**, **89 entities**, **8 relations**
- Expanded graph: **146,843 triples**, **32,602 entities**, **70 relations**
- KGE best model on the full dataset: **TransE**
- SWRL inferred `OldPerson` for **Peter** and **Marie**
- The final RAG prototype answered five evaluation questions over the local graph through a web UI
