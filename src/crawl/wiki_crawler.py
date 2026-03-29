#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_INPUT = Path("data/seed_pages.csv")
DEFAULT_OUTPUT = Path("data/crawler_output.jsonl")
DEFAULT_USER_AGENT = "KGFilmLab1Bot/1.0 (course project; contact: hakoun.yoan2@gmail.com)"


def build_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "application/json",
        }
    )
    return session


def batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def api_get(session: requests.Session, titles: list[str], sleep_seconds: float) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "extracts|info|categories",
        "inprop": "url",
        "redirects": "1",
        "cllimit": "max",
        "titles": "|".join(titles),
        "explaintext": "1",
        "exsectionformat": "plain",
    }
    response = session.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    time.sleep(sleep_seconds)
    data = response.json()
    return data.get("query", {}).get("pages", [])


def word_count(text: str) -> int:
    return len([token for token in text.split() if token.strip()])


def categories_to_list(page: dict) -> list[str]:
    return [row["title"] for row in page.get("categories", [])]


def fetch_records(
    session: requests.Session,
    titles: list[str],
    batch_size: int,
    sleep_seconds: float,
    min_words: int,
) -> list[dict]:
    records: list[dict] = []

    for batch in batched(titles, batch_size):
        pages = api_get(session, batch, sleep_seconds)
        for page in pages:
            title = page.get("title")
            text = (page.get("extract") or "").strip()
            if not title:
                continue

            if not text:
                print(f"EMPTY EXTRACT: {title}")
                continue
            n_words = word_count(text)
            if n_words < min_words:
                continue
            records.append(
                {
                    "page_id": page.get("pageid"),
                    "title": title,
                    "source_url": page.get("fullurl"),
                    "word_count": n_words,
                    "categories": categories_to_list(page),
                    "text": text,
                }
            )
    return records


def read_titles(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        return df["title"].dropna().astype(str).tolist()
    return [
        line.strip().rsplit("/", 1)[-1].replace("_", " ")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and clean Wikipedia film pages via MediaWiki API.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-words", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    titles = read_titles(args.input)
    session = build_session(args.user_agent)
    records = fetch_records(
        session=session,
        titles=titles,
        batch_size=args.batch_size,
        sleep_seconds=args.sleep_seconds,
        min_words=args.min_words,
    )
    write_jsonl(records, args.output)
    print(f"Saved {len(records)} useful pages to {args.output}")


if __name__ == "__main__":
    main()
