"""Merge preserved citation indexes and publish a conservative, evidence-labelled review inventory."""

import argparse
import csv
from datetime import date
import html
import json
from pathlib import Path
import re
import sys

import requests

from analysis.fetch_lei2024_citing_literature import get

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis_results/literature_lei2024_citing_20261027"
PRIORITY = (
    "OA007", "OA050", "OA069", "OA109", "OA190", "OA201", "OA019", "OA034", "OA085", "OA090",
    "OA035", "OA065", "OA133", "OA056", "OA038", "OA047", "OA061", "OA123", "OA146", "OA199",
    "SS002", "SS015", "SS022", "OA039", "OA070", "OA020",
)


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def records():
    oa = json.loads((OUTPUT / "openalex_brief.json").read_text(encoding="utf-8"))
    raw = json.loads((OUTPUT / "openalex_snapshot.json").read_text(encoding="utf-8"))
    original = {r["id"]: r for r in raw["results"]}
    s2 = json.loads((OUTPUT / "semantic_scholar_snapshot.json").read_text(encoding="utf-8"))
    result, by_doi, by_title = [], {}, {}
    for r in oa:
        full = original[r["openalex"]]
        row = {**r, "indexes": ["OpenAlex"], "authors": "; ".join(
            a["author"]["display_name"] for a in full.get("authorships", [])),
            "publication_date": full.get("publication_date"), "abstract_origin": "OpenAlex publisher-metadata abstract" if r["abstract"] else ""}
        result.append(row)
        if r["doi"]:
            by_doi[r["doi"].lower().split("doi.org/")[-1]] = row
        by_title[norm(r["title"])] = row
    extra = 0
    for entry in s2["results"]:
        paper = entry["citingPaper"]
        doi = (paper.get("externalIds", {}).get("DOI") or "").lower()
        row = by_doi.get(doi) or by_title.get(norm(paper["title"]))
        if row is None:
            extra += 1
            row = {"id": f"SS{extra:03d}", "title": paper["title"], "year": paper.get("year"),
                   "doi": "https://doi.org/" + doi if doi else "", "type": "index-record",
                   "source": paper.get("venue"), "authors": "", "url": paper["url"], "openalex": "",
                   "pdf": (paper.get("openAccessPdf") or {}).get("url"), "abstract": "",
                   "publication_date": paper.get("publicationDate"), "indexes": [],
                   "abstract_origin": "", "references_target": True}
            result.append(row)
            if doi:
                by_doi[doi] = row
            by_title[norm(row["title"])] = row
        row["indexes"].append("Semantic Scholar")
        row["semantic_scholar"] = paper["url"]
        if not row.get("abstract") and paper.get("abstract"):
            row["abstract"] = paper["abstract"]
            row["abstract_origin"] = "Semantic Scholar abstract"
    return result


def supplement_crossref(rows):
    cache_path = OUTPUT / "crossref_supplement.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    session = requests.Session()
    for row in rows:
        doi = (row.get("doi") or "").split("doi.org/")[-1]
        if not doi or row.get("abstract") or doi in cache:
            continue
        try:
            message = get(session, f"https://api.crossref.org/works/{doi}")["message"]
            cache[doi] = {k: message.get(k) for k in ("title", "abstract", "reference", "published", "published-online", "published-print", "type")}
        except requests.RequestException as exc:
            cache[doi] = {"error": str(exc)}
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[CROSSREF] {row['id']} abstract={bool(cache[doi].get('abstract'))}", flush=True)


def apply_crossref(rows):
    cache_path = OUTPUT / "crossref_supplement.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    for row in rows:
        doi = (row.get("doi") or "").split("doi.org/")[-1]
        record = cache.get(doi, {})
        if not row.get("abstract") and record.get("abstract"):
            row["abstract"] = html.unescape(re.sub(r"<[^>]+>", " ", record["abstract"]))
            row["abstract_origin"] = "Publisher-deposited Crossref abstract"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--crossref", action="store_true")
    parser.add_argument("--print-abstracts", action="store_true")
    args = parser.parse_args()
    rows = records()
    if args.crossref:
        supplement_crossref(rows)
    apply_crossref(rows)
    (OUTPUT / "merged_records.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged={len(rows)}; abstract available={sum(bool(r['abstract']) for r in rows)}")
    if args.print_abstracts:
        for r in rows:
            print(f"\n{r['id']} {r['title']}\n{r['abstract']}")
    annotations_path = OUTPUT / "review_annotations.json"
    if not annotations_path.exists():
        return
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    additional = json.loads((OUTPUT / "abstract_screening_notes.json").read_text(encoding="utf-8"))
    if set(annotations) & set(additional):
        raise ValueError("Conflicting manual annotation ownership")
    for identifier, note in additional.items():
        annotations[identifier] = dict(zip(("dynamic", "arrivals", "hrl", "methods", "objectives", "group", "notes"), note))
        annotations[identifier]["status"] = "作者摘要首輪核讀；缺項與全文未核項已標明"
    manual_count = len(annotations)
    for r in rows:
        if r["id"] not in annotations and re.search(r"\b(review|survey|overview)\b", r["title"], re.I):
            annotations[r["id"]] = {
                "dynamic": "綜述；非單一問題設定", "arrivals": "綜述；須按所評文獻區分", "hrl": "不適用（綜述）",
                "methods": "Review/survey", "objectives": "整理研究方法與缺口，不是同一個原始排程目標式",
                "group": "F-綜述與回顧", "status": "題名確認為綜述；未將所評他人方法當作本篇方法"}
    exported = []
    for r in rows:
        a = annotations.get(r["id"], {})
        exported.append({
            "ID": r["id"], "Title": r["title"], "Index_Year": r["year"], "Index_Publication_Date": r["publication_date"],
            "Authors": r["authors"], "Venue": r["source"], "DOI": r["doi"], "Document_Type": r["type"],
            "Citation_Indexes": "; ".join(r["indexes"]),
            "Dynamic_Scheduling": a.get("dynamic", "待確認"), "New_Job_Arrivals": a.get("arrivals", "待確認"),
            "HRL": a.get("hrl", "待確認"), "Hierarchy_Type": a.get("hierarchy", "未核定"),
            "Methods": a.get("methods", "待確認"), "Objectives": a.get("objectives", "待確認"),
            "Rescheduling_Trigger": a.get("trigger", "未核定"),
            "Stability_Meaning": a.get("stability", "未確認是否衡量原排程變動"),
            "Relevance_Group": a.get("group", "U-尚待全文/摘要核對"),
            "Review_Status": a.get("status", "僅完成引用索引與書目核對，未完成方法分類"),
            "Abstract_Available": bool(r["abstract"]), "Evidence_URL": a.get("url") or r["doi"] or r["url"],
            "Notes": a.get("notes", ""), "Listed_After_Cutoff": bool(r["publication_date"] and r["publication_date"] > "2026-10-27"),
        })
    if set(annotations) - {r["id"] for r in rows}:
        raise ValueError("Annotation IDs absent from merged inventory")
    for name, subset in (("all_citing_literature.csv", exported),
                         ("reviewed_literature.csv", [r for r in exported if r["ID"] in annotations]),
                         ("priority_comparison.csv", [next(r for r in exported if r["ID"] == key) for key in PRIORITY])):
        with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(exported[0]))
            writer.writeheader()
            writer.writerows(subset)
    summary = {"retrieval_date": str(date(2026, 10, 27)), "openalex_records": 201, "semantic_scholar_records": 160,
               "merged_unique_bibliographic_records": len(rows), "overlap": 361-len(rows),
               "manually_screened_records": manual_count, "review_title_screened_records": len(annotations)-manual_count,
               "annotated_records": len(annotations), "not_yet_classified": len(rows)-len(annotations),
               "abstracts_available": sum(bool(r["abstract"]) for r in rows),
               "post_cutoff_index_dates": sum(r["Listed_After_Cutoff"] for r in exported),
               "completeness": "All pages returned by the two public citation indexes, not all worldwide citations. Preprints and journal extensions may remain separate."}
    (OUTPUT / "coverage.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT / "reading_guide.txt").write_text(
        "Citation review snapshot: 2026-10-27\n"
        "Target DOI: 10.1109/TII.2023.3272661 (IEEE TII 20(1), 1007-1018, 2024; online 2023).\n"
        "all_citing_literature.csv: union of all pages from OpenAlex and Semantic Scholar.\n"
        "reviewed_literature.csv: manually screened abstracts/pages plus title-identified reviews.\n"
        "priority_comparison.csv: 26 particularly relevant comparisons.\n"
        "Index_Year is not necessarily the final journal issue year.\n"
        "Citation_Indexes identify database citation edges, not independently audited full reference lists.\n"
        "Missing information remains explicitly unconfirmed; absence in an abstract is not proof of absence.\n"
        "Hierarchical action decomposition is distinguished from temporally extended HRL options.\n"
        "Dynamic graph construction, real-time inference, and multi-agent architectures do not alone prove\n"
        "unforeseen job arrivals, exogenous dynamic scheduling, or HRL.\n"
        "Stability may mean policy/reward variance, completion-time deviations, makespan delay rate,\n"
        "or actual incumbent-schedule disruption; these are not interchangeable.\n"
        "Preprints, theses and journal extensions may refer to the same underlying research.\n"
        "The corpus is not claimed to exhaust Scopus, Web of Science, Google Scholar or all worldwide citations.\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
