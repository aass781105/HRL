"""Build static and dynamic comparison CSVs for old PPO versus mk3."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_RE = re.compile(
    r"Run 01/1 env_seed=(?P<seed>\d+) sample_seed=\d+ \| "
    r"MK=(?P<mk>[-+]?\d+(?:\.\d+)?), TD=(?P<td>[-+]?\d+(?:\.\d+)?), "
    r"Releases=(?P<releases>\d+), Flip=(?P<flip>\d+), MCh=(?P<mch>\d+)"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_pair(value: str) -> tuple[float, float]:
    mk, td = (part.strip() for part in value.split("/", 1))
    return float(mk), float(td)


def pair_text(mk: float, td: float) -> str:
    return f"{mk:.3f} / {td:.3f}"


def parse_dynamic_log(path: Path) -> dict[str, float]:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    matches = list(RUN_RE.finditer(text))
    if not matches:
        raise ValueError(f"No final run summary found in {path}")
    match = matches[-1]
    return {
        "mk": float(match.group("mk")),
        "td": float(match.group("td")),
        "releases": int(match.group("releases")),
        "flip": int(match.group("flip")),
        "mch": int(match.group("mch")),
    }


def read_static(path: Path) -> dict[str, tuple[float, float]]:
    return {
        row["scale"]: (
            float(row["makespan_mean"]),
            float(row["total_tardiness_mean"]),
        )
        for row in read_csv(path)
    }


def build_static(old_path: Path, mk3_path: Path) -> list[dict[str, str]]:
    old = read_static(old_path)
    mk3 = read_static(mk3_path)
    if set(old) != set(mk3):
        raise ValueError("Static summary cases do not match")
    return [
        {
            "case": case,
            "old_ppo": pair_text(*old[case]),
            "mk3": pair_text(*mk3[case]),
        }
        for case in old
    ]


def build_dynamic(
    old_path: Path, dynamic_root: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    old_rows = {row["case"]: parse_pair(row["old_ppo"]) for row in read_csv(old_path)}
    cases = []
    for scenario in ("urgent", "burst_cluster"):
        for seed in (1, 2, 3):
            case = f"{scenario}-seed{seed}"
            log_path = dynamic_root / f"mk3_{scenario}_seed{seed}.log"
            if not log_path.is_file():
                raise FileNotFoundError(log_path)
            if case not in old_rows:
                raise ValueError(f"Missing old PPO reference case: {case}")
            result = parse_dynamic_log(log_path)
            cases.append(
                {
                    "case": case,
                    "old_ppo": pair_text(*old_rows[case]),
                    "mk3": pair_text(result["mk"], result["td"]),
                }
            )

    details = []
    for row in cases:
        result = parse_dynamic_log(dynamic_root / f"mk3_{row['case'].replace('-', '_')}.log")
        old_mk, old_td = parse_pair(
            next(item["old_ppo"] for item in read_csv(old_path) if item["case"] == row["case"])
        )
        details.append(
            {
                "case": row["case"],
                "old_mk": f"{old_mk:.3f}",
                "old_td": f"{old_td:.3f}",
                "mk3_mk": f"{result['mk']:.3f}",
                "mk3_td": f"{result['td']:.3f}",
                "mk3_releases": str(result["releases"]),
                "mk3_flip": str(result["flip"]),
                "mk3_mch": str(result["mch"]),
            }
        )
    return cases, details


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-dynamic", type=Path, required=True)
    parser.add_argument("--dynamic-root", type=Path, required=True)
    parser.add_argument("--old-static", type=Path, required=True)
    parser.add_argument("--mk3-static", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    dynamic_rows, dynamic_details = build_dynamic(args.old_dynamic, args.dynamic_root)
    static_rows = build_static(args.old_static, args.mk3_static)
    write_csv(args.output_dir / "lower_ppo_dynamic_comparison_old_mk3.csv", dynamic_rows)
    write_csv(args.output_dir / "lower_ppo_dynamic_comparison_old_mk3_details.csv", dynamic_details)
    write_csv(args.output_dir / "lower_ppo_static_comparison_old_mk3.csv", static_rows)
    print(f"Wrote comparison CSVs to {args.output_dir}")


if __name__ == "__main__":
    main()
