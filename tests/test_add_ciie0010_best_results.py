"""Check sensitivity table extension without scheduling simulations."""

from pathlib import Path
import tempfile
import unittest

from analysis import add_ciie0010_best_results as extension


class AddCIIE0010Tests(unittest.TestCase):
    def test_combine_preserves_rows_and_rejects_duplicates(self):
        previous = [{"Method_Key": f"m{i//5}", "Seed": i % 5 + 1} for i in range(65)]
        fresh = [{"Method_Key": extension.METHOD, "Seed": seed} for seed in range(1, 6)]
        self.assertEqual(extension.combine(previous, fresh)[:65], previous)
        with self.assertRaises(ValueError):
            extension.combine(previous, fresh[:4])
        with self.assertRaises(ValueError):
            extension.combine(previous, fresh[:-1] + [fresh[0]])

    def test_report_includes_real_0010_separately_from_periodic(self):
        evaluation = extension.evaluation
        shared = {"model": "CIIE0505", "s": .5, "p": .5, "phase": "best_equals_last",
                  "update": 300, "label": "HRL CIIE0505 best=last"}
        rows = evaluation.cached_results(shared)
        spec = {"model": "CIIE0010", "s": 0., "p": 1., "phase": "best_val",
                "update": 40, "label": "HRL CIIE0010 best_val"}
        additions = [{**r, "Method_Key": extension.METHOD, "Method": spec["label"]}
                     for r in rows if r["Method_Key"] == "c01"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation.report(rows + additions, {extension.METHOD: spec}, root)
            table = evaluation.common.read_csv(root / "objective_ratio_best_periodic_mean_std.csv")
            self.assertEqual({r["Method_Key"] for r in table if r["Stability_Performance_Ratio"] == "0:1"},
                             {extension.METHOD, "slack0", "c01"})


if __name__ == "__main__":
    unittest.main()
