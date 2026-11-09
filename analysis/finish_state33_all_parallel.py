"""Start all remaining cases without discarding the six active simulations."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
from pathlib import Path
import time

import psutil

from analysis import run_mix_state33_comparison as evaluation


ROOT = evaluation.OUTPUT
PARENT_PID = 20656
ACTIVE = {
    25944: ("baseline", 1), 504: ("baseline", 2), 8312: ("baseline", 3),
    21560: ("baseline", 4), 21952: ("baseline", 5), 33440: ("urgent", 2),
}
EXTRA = [("urgent", seed) for seed in (3, 4, 5)] + [("burst_cluster", seed) for seed in range(1, 6)]


def init_extra():
    evaluation.OUTPUT = ROOT / "extra"
    evaluation.init_worker()


def save(rows, controls):
    ordered = sorted(rows.values(), key=lambda r: (evaluation.SCENARIOS.index(r["Scenario"]), int(r["Seed"])))
    evaluation.write_csv(ROOT / "new_model_results.csv", ordered)
    evaluation.write_csv(ROOT / "all_seed_results.csv", ordered + controls)


def main():
    values, controls, hashes, inputs, _ = evaluation.preflight()
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["inputs_sha256"] == inputs
    rows = {(r["Scenario"], int(r["Seed"])):
            evaluation.canonical_row(r, "state33", ROOT / "new_model_results.csv", "new_simulation")
            for r in evaluation.read_csv(ROOT / "new_model_results.csv")}
    assert set(rows) == {("urgent", 1)}
    parent = psutil.Process(PARENT_PID)
    assert parent.cmdline()[1] == "analysis/run_mix_state33_comparison.py"
    for pid, (scenario, seed) in ACTIVE.items():
        worker = psutil.Process(pid)
        assert worker.ppid() == PARENT_PID
        expected = str(ROOT / "console" / f"{scenario}_s{seed}.log")
        assert expected in {f.path for f in worker.open_files()}, (pid, expected)
    for row in rows.values():
        evaluation.verify_row(row, hashes)
    # Freeze only the old coordinator. Its active workers finish normally;
    # queued work is handled by the separate eight-worker executor below.
    parent.suspend()
    manifest["parallel_extension"] = {
        "active_preserved": list(ACTIVE.values()), "additional_started": EXTRA,
        "total_concurrent_simulations": 14,
        "driver": str(Path(__file__)), "driver_sha256": evaluation.sha256(Path(__file__)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[PARALLEL] Existing 6 preserved; launching remaining 8; total 14.", flush=True)
    remaining = dict(ACTIVE)
    failures = []
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_extra) as pool:
        futures = {pool.submit(evaluation.run_new, values, *job): job for job in EXTRA}
        while futures or remaining:
            for pid, key in list(remaining.items()):
                path = ROOT / "completed" / f"{key[0]}_s{key[1]}.json"
                if not path.exists():
                    if not psutil.pid_exists(pid):
                        failures.append((key, "Original worker exited before saving its result"))
                        del remaining[pid]
                    continue
                try:
                    row = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                evaluation.verify_row(row, hashes)
                assert (row["Scenario"], int(row["Seed"])) == key
                rows[key] = row
                save(rows, controls)
                # Stop this owned worker only after its assigned case is safe.
                # It may have briefly picked up an obsolete queued duplicate.
                worker = psutil.Process(pid)
                assert worker.ppid() == PARENT_PID
                worker.terminate()
                del remaining[pid]
                print(f"[DONE {len(rows)}/15] {key} OBJ={float(row['OBJ']):.2f}", flush=True)
            done, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED) if futures else (set(), set())
            for future in done:
                key = futures.pop(future)
                try:
                    row = future.result()
                    evaluation.verify_row(row, hashes)
                    rows[key] = row
                    save(rows, controls)
                    print(f"[DONE {len(rows)}/15] {key} OBJ={float(row['OBJ']):.2f}", flush=True)
                except Exception as exc:
                    failures.append((key, repr(exc)))
                    print(f"[ERROR, OTHER CASES CONTINUE] {key}: {exc!r}", flush=True)
            if not futures and remaining:
                time.sleep(1)
            if not remaining and psutil.pid_exists(PARENT_PID):
                parent.terminate()
                parent.wait(timeout=10)
    if failures:
        raise RuntimeError(f"Completed cases preserved; incomplete cases: {failures}")
    assert len(rows) == 15
    assert all(evaluation.sha256(Path(path)) == digest for path, digest in inputs.items())
    evaluation.report(list(rows.values()) + controls)
    print(f"[COMPLETE] 15 new / 45 cached; all checks passed: {ROOT}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
