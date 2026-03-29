#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path
from typing import Iterable, Iterator

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_OUTPUT_URLS = Path("data/seed_urls.txt")
DEFAULT_OUTPUT_CSV = Path("data/seed_pages.csv")
DEFAULT_CATEGORIES_FILE = Path("data/film_categories.txt")
DEFAULT_USER_AGENT = "KGFilmLab1Bot/1.0 (course project; contact: your_email@example.com)"


def build_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "application/json",
        }
    )
    return session


def api_get(session: requests.Session, params: dict, sleep_seconds: float) -> dict:
    response = session.get(API_URL, params=params, timeout=60)
    response.raise_for_status()
    time.sleep(sleep_seconds)
    return response.json()


def normalize_category_name(name: str) -> str:
    name = name.strip()
    if not name:
        return name
    if not name.startswith("Category:"):
        name = f"Category:{name}"
    return name.replace(" ", "_")


def read_categories(path: Path) -> list[str]:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(normalize_category_name(line))
    return lines


def iter_category_members(
    session: requests.Session,
    category: str,
    member_type: str,
    sleep_seconds: float,
) -> Iterator[dict]:
    cont = None
    while True:
        params = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": member_type,
            "cmnamespace": "0",
            "cmlimit": "500",
        }
        if cont:
            params["cmcontinue"] = cont
        data = api_get(session, params=params, sleep_seconds=sleep_seconds)
        for item in data.get("query", {}).get("categorymembers", []):
            yield item
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            break


def collect_page_titles(
    session: requests.Session,
    seed_categories: Iterable[str],
    max_pages: int,
    max_depth: int,
    sleep_seconds: float,
) -> list[dict]:
    seen_categories: set[str] = set()
    seen_titles: set[str] = set()
    pages: list[dict] = []

    queue = deque((category, 0) for category in seed_categories)

    while queue and len(pages) < max_pages:
        category, depth = queue.popleft()
        if category in seen_categories:
            continue
        seen_categories.add(category)

        for item in iter_category_members(session, category, "page", sleep_seconds):
            title = item["title"]
            if title in seen_titles:
                continue
            seen_titles.add(title)
            pages.append(
                {
                    "pageid": item["pageid"],
                    "title": title,
                    "from_category": category,
                }
            )
            if len(pages) >= max_pages:
                break

        if depth < max_depth and len(pages) < max_pages:
            for item in iter_category_members(session, category, "subcat", sleep_seconds):
                subcat = item["title"]
                if subcat not in seen_categories:
                    queue.append((subcat, depth + 1))

    return pages[:max_pages]


def title_to_url(title: str) -> str:
    return f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"


def write_outputs(records: list[dict], url_path: Path, csv_path: Path) -> None:
    url_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with url_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(f"{title_to_url(row['title'])}\n")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pageid", "title", "url", "from_category"])
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    "pageid": row["pageid"],
                    "title": row["title"],
                    "url": title_to_url(row["title"]),
                    "from_category": row["from_category"],
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Wikipedia film page seeds via MediaWiki API.")
    parser.add_argument("--categories-file", type=Path, default=DEFAULT_CATEGORIES_FILE)
    parser.add_argument("--output-urls", type=Path, default=DEFAULT_OUTPUT_URLS)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--max-pages", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    categories = read_categories(args.categories_file)
    session = build_session(args.user_agent)
    records = collect_page_titles(
        session=session,
        seed_categories=categories,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        sleep_seconds=args.sleep_seconds,
    )
    write_outputs(records, args.output_urls, args.output_csv)
    print(f"Collected {len(records)} film pages.")
    print(f"URLs saved to: {args.output_urls}")
    print(f"Metadata saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
