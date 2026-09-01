"""Build four-model lower-level PPO comparison tables from completed tests."""

from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OLD_STATIC = ROOT / "test_results/lower_level/lower_ppo_static_comparison_old_mk3.csv"
OLD_DYNAMIC = ROOT / "test_results/lower_level/lower_ppo_dynamic_comparison_old_mk3.csv"
OLD_DYNAMIC_DETAILS = ROOT / "test_results/lower_level/lower_ppo_dynamic_comparison_old_mk3_details.csv"
FRESH50_DYNAMIC_ROOT = ROOT / "test_results/lower_level/fresh50_dynamic_20260825"
FRESH50_NOSTAB_STATIC = ROOT / (
    "test_results/lower_level/"
    "range_due_test_ll_fresh50_nostab_20_30_sample10_20260825_103553/"
    "103553_summary_by_scale.csv"
)
FRESH50_STAB_STATIC = ROOT / (
    "test_results/lower_level/"
    "range_due_test_ll_fresh50_stabstate_20_30_sample10_20260825_103725/"
    "103725_summary_by_scale.csv"
)

FINAL_RE = re.compile(
    r"Run 01/1 env_seed=(?P<seed>\d+) sample_seed=(?P<sample>\d+) \| "
    r"MK=(?P<mk>[0-9.]+), TD=(?P<td>[0-9.]+), Releases=(?P<releases>\d+)"
    r"(?:, Flip=(?P<flip>\d+), MCh=(?P<mch>\d+))?"
)
LOG_NAME_RE = re.compile(
    r"^(?P<model>fresh50_nostab|fresh50_stabstate)_"
    r"(?P<scenario>urgent|burst_cluster)_(?P<seed>seed\d+)$"
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt_pair(mk: float, td: float) -> str:
    return f"{mk:.3f} / {td:.3f}"


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:256]:
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def read_compact(path: Path) -> dict[str, dict[str, str]]:
    return {row["case"]: row for row in read_rows(path)}


def parse_static(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in read_rows(path):
        result[row["scale"]] = fmt_pair(
            float(row["makespan_mean"]),
            float(row["total_tardiness_mean"]),
        )
    return result


def parse_dynamic_logs() -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for path in sorted(FRESH50_DYNAMIC_ROOT.glob("fresh50_*.log")):
        match = FINAL_RE.search(read_text_auto(path))
        if match is None:
            raise RuntimeError(f"No final run summary found in {path}")
        name_match = LOG_NAME_RE.match(path.stem)
        if name_match is None:
            raise RuntimeError(f"Unexpected dynamic log name: {path.name}")
        model = name_match.group("model")
        scenario = name_match.group("scenario")
        seed = name_match.group("seed")
        case = f"{scenario}-{seed}"
        values = match.groupdict()
        result[f"{model}:{case}"] = {
            "mk": float(values["mk"]),
            "td": float(values["td"]),
            "releases": int(values["releases"]),
            "flip": int(values["flip"] or 0),
            "mch": int(values["mch"] or 0),
        }
    expected = {
        f"{model}:{scenario}-seed{seed}"
        for model in ("fresh50_nostab", "fresh50_stabstate")
        for scenario in ("urgent", "burst_cluster")
        for seed in (1, 2, 3)
    }
    if set(result) != expected:
        missing = sorted(expected - set(result))
        extra = sorted(set(result) - expected)
        raise RuntimeError(f"Dynamic case mismatch; missing={missing}, extra={extra}")
    return result


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    old_static = read_compact(OLD_STATIC)
    old_dynamic = read_compact(OLD_DYNAMIC)
    fresh50_nostab_static = parse_static(FRESH50_NOSTAB_STATIC)
    fresh50_stab_static = parse_static(FRESH50_STAB_STATIC)
    dynamic = parse_dynamic_logs()

    static_rows = []
    for case in old_static:
        static_rows.append(
            {
                "case": case,
                "old_ppo": old_static[case]["old_ppo"],
                "fresh100": old_static[case]["mk3"],
                "fresh50_nostab": fresh50_nostab_static[case],
                "fresh50_stabstate": fresh50_stab_static[case],
            }
        )

    dynamic_rows = []
    detail_rows = []
    old_detail = {row["case"]: row for row in read_rows(OLD_DYNAMIC_DETAILS)}
    for case in old_dynamic:
        nostab = dynamic[f"fresh50_nostab:{case}"]
        stab = dynamic[f"fresh50_stabstate:{case}"]
        dynamic_rows.append(
            {
                "case": case,
                "old_ppo": old_dynamic[case]["old_ppo"],
                "fresh100": old_dynamic[case]["mk3"],
                "fresh50_nostab": fmt_pair(float(nostab["mk"]), float(nostab["td"])),
                "fresh50_stabstate": fmt_pair(float(stab["mk"]), float(stab["td"])),
            }
        )
        detail_rows.append(
            {
                "case": case,
                "old_mk": old_detail[case]["old_mk"],
                "old_td": old_detail[case]["old_td"],
                "fresh100_mk": old_detail[case]["mk3_mk"],
                "fresh100_td": old_detail[case]["mk3_td"],
                "fresh100_releases": old_detail[case]["mk3_releases"],
                "fresh100_flip": old_detail[case]["mk3_flip"],
                "fresh100_mch": old_detail[case]["mk3_mch"],
                "fresh50_nostab_mk": f"{nostab['mk']:.3f}",
                "fresh50_nostab_td": f"{nostab['td']:.3f}",
                "fresh50_nostab_releases": nostab["releases"],
                "fresh50_nostab_flip": nostab["flip"],
                "fresh50_nostab_mch": nostab["mch"],
                "fresh50_stabstate_mk": f"{stab['mk']:.3f}",
                "fresh50_stabstate_td": f"{stab['td']:.3f}",
                "fresh50_stabstate_releases": stab["releases"],
                "fresh50_stabstate_flip": stab["flip"],
                "fresh50_stabstate_mch": stab["mch"],
            }
        )

    output_dir = ROOT / "test_results/lower_level"
    write_csv(
        output_dir / "lower_ppo_static_comparison_four_models.csv",
        ["case", "old_ppo", "fresh100", "fresh50_nostab", "fresh50_stabstate"],
        static_rows,
    )
    write_csv(
        output_dir / "lower_ppo_dynamic_comparison_four_models.csv",
        ["case", "old_ppo", "fresh100", "fresh50_nostab", "fresh50_stabstate"],
        dynamic_rows,
    )
    write_csv(
        output_dir / "lower_ppo_dynamic_comparison_four_models_details.csv",
        list(detail_rows[0]),
        detail_rows,
    )
    print("Static:", output_dir / "lower_ppo_static_comparison_four_models.csv")
    print("Dynamic:", output_dir / "lower_ppo_dynamic_comparison_four_models.csv")
    print("Details:", output_dir / "lower_ppo_dynamic_comparison_four_models_details.csv")


if __name__ == "__main__":
    main()
