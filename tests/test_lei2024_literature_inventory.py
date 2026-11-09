"""Read-only checks of citation coverage and conservative review export."""

import csv
import json
import unittest

from analysis import build_lei2024_literature_inventory as review


class CitationInventoryTests(unittest.TestCase):
    def test_union_and_database_citation_edges(self):
        rows = review.records()
        self.assertEqual(len(rows), 224)
        self.assertEqual(len({r["id"] for r in rows}), 224)
        self.assertEqual(sum("OpenAlex" in r["indexes"] for r in rows), 201)
        self.assertEqual(sum("Semantic Scholar" in r["indexes"] for r in rows), 160)
        self.assertTrue(all(r["references_target"] for r in rows))

    def test_exports_keep_unknowns_and_original_titles(self):
        with (review.OUTPUT / "all_citing_literature.csv").open(encoding="utf-8-sig", newline="") as handle:
            table = list(csv.DictReader(handle))
        self.assertEqual(len(table), 224)
        self.assertEqual({r["ID"]: r["Title"] for r in table}, {r["id"]: r["title"] for r in review.records()})
        self.assertEqual(sum(r["Relevance_Group"].startswith("U-") and "未完成" in r["Review_Status"] for r in table), 62)
        with (review.OUTPUT / "priority_comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
            priority = list(csv.DictReader(handle))
        self.assertEqual([r["ID"] for r in priority], list(review.PRIORITY))
        self.assertEqual(len(priority), 26)

    def test_stability_and_hierarchical_terms_are_not_conflated(self):
        notes = json.loads((review.OUTPUT / "review_annotations.json").read_text(encoding="utf-8"))
        self.assertIn("reward", notes["OA020"]["stability"])
        self.assertIn("completion-time", notes["OA133"]["objectives"])
        self.assertIn("否", notes["OA056"]["hrl"])
        self.assertIn("未確認", notes["OA109"]["arrivals"])


if __name__ == "__main__":
    unittest.main()
