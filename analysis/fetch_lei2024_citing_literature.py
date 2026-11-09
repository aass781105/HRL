"""Preserve public citation-index records for the Lei et al. HRL scheduling review."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis_results/literature_lei2024_citing_20261027"
DOI = "10.1109/TII.2023.3272661"


def get(session, url, **kwargs):
    for attempt in range(4):
        response = session.get(url, timeout=50, **kwargs)
        if response.status_code not in (429, 500, 502, 503):
            response.raise_for_status()
            return response.json()
        time.sleep(2 ** attempt)
    response.raise_for_status()


def abstract(record):
    inverted = record.get("abstract_inverted_index") or {}
    indexed = [(position, word) for word, positions in inverted.items() for position in positions]
    return " ".join(word for _, word in sorted(indexed))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    session = requests.Session()
    session.headers["User-Agent"] = "Scholarly-citation-literature-review/1.0"
    target = get(session, f"https://api.openalex.org/works/doi:{DOI}")
    work_id = target["id"].rsplit("/", 1)[-1]
    records, page_number, pages = [], 1, []
    while True:
        params = {"filter": f"cites:{work_id}", "per-page": 200, "page": page_number}
        page = get(session, "https://api.openalex.org/works", params=params)
        pages.append({"url": requests.Request("GET", "https://api.openalex.org/works", params=params).prepare().url,
                      "meta": page["meta"]})
        records.extend(page["results"])
        if len(records) >= page["meta"]["count"] or not page["results"]:
            break
        page_number += 1
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)) or len(records) != pages[0]["meta"]["count"]:
        raise ValueError("Citation pagination incomplete or duplicated")
    snapshot = {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "target": target,
                "pages": pages, "results": records}
    (OUTPUT / "openalex_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = []
    for index, record in enumerate(sorted(records, key=lambda r: (r["publication_year"], r["title"].lower())), 1):
        brief.append({"id": f"OA{index:03d}", "openalex": record["id"], "title": record["title"],
                      "year": record["publication_year"], "doi": record.get("doi"), "type": record["type"],
                      "source": (record.get("primary_location", {}).get("source") or {}).get("display_name"),
                      "url": record["primary_location"].get("landing_page_url"),
                      "pdf": (record.get("best_oa_location") or {}).get("pdf_url"),
                      "abstract": abstract(record), "references_target": target["id"] in record.get("referenced_works", [])})
    (OUTPUT / "openalex_brief.json").write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TARGET {work_id}; cited_by_count={target['cited_by_count']}; fetched={len(records)}; abstracts={sum(bool(r['abstract']) for r in brief)}")
    for r in brief:
        print(f"{r['id']} {r['year']} | {r['title']} | {r['doi']} | abstract={bool(r['abstract'])}")


def semantic_scholar():
    session = requests.Session()
    base = "https://api.semanticscholar.org/graph/v1"
    target = get(session, f"{base}/paper/DOI:{DOI}", params={"fields": "title,citationCount,paperId,url"})
    fields = "title,abstract,year,externalIds,url,publicationDate,venue,openAccessPdf"
    records, offset, pages = [], 0, []
    while True:
        url = f"{base}/paper/{target['paperId']}/citations"
        params = {"fields": fields, "offset": offset, "limit": 1000}
        page = get(session, url, params=params)
        pages.append({"url": requests.Request("GET", url, params=params).prepare().url,
                      "offset": offset, "count": len(page["data"])})
        records.extend(page["data"])
        if "next" not in page:
            break
        offset = page["next"]
    (OUTPUT / "semantic_scholar_snapshot.json").write_text(json.dumps({
        "retrieved_utc": datetime.now(timezone.utc).isoformat(), "target": target,
        "pages": pages, "results": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Semantic Scholar citations={target['citationCount']}; fetched={len(records)}")


if __name__ == "__main__":
    if "--semantic-scholar" in sys.argv:
        semantic_scholar()
    else:
        main()
