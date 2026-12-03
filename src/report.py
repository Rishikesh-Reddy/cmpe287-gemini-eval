"""Build the results report from everything in results/.

Run:
    python src/report.py

Reads:
    cases/cases_*.json
    results/judged_cases_*.jsonl
    results/selftest_*.json

Writes into results/:
    report.md
    summary_by_type.csv
    summary_by_area.csv
    failures.csv
    chart_areas.png
    chart_types.png

A case PASSES when the majority of its runs pass.

Consistency means all runs for a case received the same final verdict.

Suggested severity:
    Critical = a checkable answer was wrong
    High     = memory/context failure or adversarial failure
    Medium   = everything else

Severity is only a first guess and should be reviewed before inclusion
in the final report.
"""

import csv
import glob
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT, load_cases, read_jsonl  # noqa: E402


THRESHOLD = 0.85


def kappa(pairs):
    """Cohen's kappa for two raters over pass/fail pairs."""

    n = len(pairs)

    if n == 0:
        return None

    observed_agreement = (
        sum(
            1
            for a, b in pairs
            if a == b
        )
        / n
    )

    judge_a_pass_rate = (
        sum(
            1
            for a, _ in pairs
            if a == "pass"
        )
        / n
    )

    judge_b_pass_rate = (
        sum(
            1
            for _, b in pairs
            if b == "pass"
        )
        / n
    )

    expected_agreement = (
        judge_a_pass_rate
        * judge_b_pass_rate
        + (1 - judge_a_pass_rate)
        * (1 - judge_b_pass_rate)
    )

    if expected_agreement == 1:
        return 1.0

    return (
        observed_agreement
        - expected_agreement
    ) / (
        1
        - expected_agreement
    )


def severity(case, verdicts):
    """Suggest a first-pass severity for a failed case."""

    if case["validator"] in (
        "exact",
        "numeric",
        "code_tests",
    ):
        return "Critical"

    if (
        case["area"] == "memory"
        or case["kind"] == "adversarial"
    ):
        return "High"

    return "Medium"


def extract_judge_quality(record):
    """
    Extract one Judge A/B comparison per candidate response.

    If the response was judged multiple times, take the majority
    verdict for Judge A and Judge B separately. This prevents
    judge_repeats from inflating the number of judged responses.

    Tiebreak usage is counted once per candidate response.
    """

    rounds = record.get("rounds", [])

    if rounds:
        judge_a_votes = []
        judge_b_votes = []
        tiebreak_used = False

        for panel in rounds:
            judge_a = panel.get("judge_a")
            judge_b = panel.get("judge_b")

            if (
                judge_a
                and judge_a.get("verdict")
                in ("pass", "fail")
            ):
                judge_a_votes.append(
                    judge_a["verdict"]
                )

            if (
                judge_b
                and judge_b.get("verdict")
                in ("pass", "fail")
            ):
                judge_b_votes.append(
                    judge_b["verdict"]
                )

            if panel.get("tiebreak_used"):
                tiebreak_used = True

        def majority(votes):
            passes = votes.count("pass")
            fails = votes.count("fail")

            if passes > fails:
                return "pass"

            if fails > passes:
                return "fail"

            return None

        judge_a_verdict = majority(
            judge_a_votes
        )

        judge_b_verdict = majority(
            judge_b_votes
        )

        pairs = []

        if (
            judge_a_verdict
            and judge_b_verdict
        ):
            pairs.append(
                (
                    judge_a_verdict,
                    judge_b_verdict,
                )
            )

        return (
            pairs,
            1 if tiebreak_used else 0,
        )

    # Backward compatibility with old result format.
    judge_a = record.get("judge_a")
    judge_b = record.get("judge_b")

    pairs = []

    if (
        judge_a
        and judge_b
        and judge_a.get("verdict")
        in ("pass", "fail")
        and judge_b.get("verdict")
        in ("pass", "fail")
    ):
        pairs.append(
            (
                judge_a["verdict"],
                judge_b["verdict"],
            )
        )

    return (
        pairs,
        1 if record.get("tiebreak") else 0,
    )


def failure_reason(record):
    """
    Return a useful judge reason for a failed response.

    Prefer a judge whose verdict matches the final fail verdict.
    Supports current nested and older result formats.
    """

    if record.get("verdict") != "fail":
        return ""

    rounds = record.get("rounds", [])

    if rounds:
        for panel in rounds:
            for name in (
                "judge_a",
                "judge_b",
                "judge_c",
            ):
                judge = panel.get(name)

                if (
                    judge
                    and judge.get("verdict") == "fail"
                    and judge.get("reason")
                ):
                    return judge["reason"]

    # Backward compatibility.
    for name in (
        "judge_a",
        "judge_b",
        "judge_c",
    ):
        judge = record.get(name)

        if (
            judge
            and judge.get("verdict") == "fail"
            and judge.get("reason")
        ):
            return judge["reason"]

    return record.get("reason", "")


def main():
    res = ROOT / "results"

    cases = {}

    # Keep the exact case files so we know the exact judged
    # filenames that belong in the report.
    case_files = sorted(
        glob.glob(
            str(
                ROOT
                / "cases"
                / "cases_*.json"
            )
        )
    )

    for case_file in case_files:
        for case in load_cases(case_file):
            cases[case["id"]] = case

    judged = defaultdict(list)

    ab_pairs = []
    tiebreaks = 0

    # Read only the exact judged output corresponding to each
    # cases_*.json file.
    #
    # This prevents files such as
    # judged_cases_reasoning_backup.jsonl
    # from being counted accidentally.
    for case_file in case_files:
        case_path = ROOT / "cases" / (
            case_file.split("/")[-1]
        )

        judged_path = (
            res
            / f"judged_{case_path.stem}.jsonl"
        )

        if not judged_path.exists():
            continue

        latest = {}

        for record in read_jsonl(judged_path):
            key = (
                record["case_id"],
                record["run"],
            )

            # Keep the latest record for each run.
            latest[key] = record

        for (
            case_id,
            _run,
        ), record in latest.items():

            if case_id not in cases:
                continue

            if record.get("verdict") not in (
                "pass",
                "fail",
            ):
                continue

            judged[case_id].append(record)

            pairs, tie_count = (
                extract_judge_quality(
                    record
                )
            )

            ab_pairs.extend(pairs)
            tiebreaks += tie_count

    if not judged:
        raise SystemExit(
            "No judged results found in results/. "
            "Run run.py and judge.py first."
        )

    rows = []

    for case_id, runs in judged.items():
        case = cases[case_id]

        passes = sum(
            1
            for record in runs
            if record["verdict"] == "pass"
        )

        case_pass = (
            passes * 2
            > len(runs)
        )

        rows.append(
            {
                "id": case_id,
                "area": case["area"],
                "type": case["type"],
                "course": case["course"],
                "kind": case["kind"],
                "validator": case["validator"],
                "runs": len(runs),
                "passes": passes,
                "case_pass": case_pass,
                "consistent": passes
                in (
                    0,
                    len(runs),
                ),
                "case": case,
                "verdicts": runs,
            }
        )

    by_type = defaultdict(list)
    by_area = defaultdict(list)

    for row in rows:
        by_type[
            (
                row["area"],
                row["type"],
            )
        ].append(row)

        by_area[
            row["area"]
        ].append(row)

    def rate(group):
        return (
            sum(
                1
                for item in group
                if item["case_pass"]
            )
            / len(group)
        )

    def consistency(group):
        return (
            sum(
                1
                for item in group
                if item["consistent"]
            )
            / len(group)
        )

    # ---------------------------------------------------------
    # Summary by type
    # ---------------------------------------------------------

    with open(
        res / "summary_by_type.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "area",
                "type",
                "cases",
                "passed",
                "failed",
                "pass_rate",
                "consistency",
                "meets_85pct",
            ]
        )

        for (
            area,
            case_type,
        ), group in sorted(
            by_type.items()
        ):
            passed = sum(
                1
                for item in group
                if item["case_pass"]
            )

            writer.writerow(
                [
                    area,
                    case_type,
                    len(group),
                    passed,
                    len(group) - passed,
                    f"{rate(group):.3f}",
                    f"{consistency(group):.3f}",
                    rate(group) >= THRESHOLD,
                ]
            )

    # ---------------------------------------------------------
    # Summary by area
    # ---------------------------------------------------------

    with open(
        res / "summary_by_area.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "area",
                "cases",
                "passed",
                "failed",
                "pass_rate",
                "consistency",
            ]
        )

        for area, group in sorted(
            by_area.items()
        ):
            passed = sum(
                1
                for item in group
                if item["case_pass"]
            )

            writer.writerow(
                [
                    area,
                    len(group),
                    passed,
                    len(group) - passed,
                    f"{rate(group):.3f}",
                    f"{consistency(group):.3f}",
                ]
            )

    # ---------------------------------------------------------
    # Failed cases
    # ---------------------------------------------------------

    fails = [
        row
        for row in rows
        if not row["case_pass"]
    ]

    with open(
        res / "failures.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "id",
                "area",
                "type",
                "course",
                "kind",
                "passes_of_runs",
                "suggested_severity",
                "judge_reason",
            ]
        )

        for row in sorted(
            fails,
            key=lambda item: item["id"],
        ):
            reason = ""

            for verdict in row["verdicts"]:
                if verdict["verdict"] == "fail":
                    reason = failure_reason(
                        verdict
                    )

                    if reason:
                        break

            writer.writerow(
                [
                    row["id"],
                    row["area"],
                    row["type"],
                    row["course"],
                    row["kind"],
                    (
                        f"{row['passes']}/"
                        f"{row['runs']}"
                    ),
                    severity(
                        row["case"],
                        row["verdicts"],
                    ),
                    reason,
                ]
            )

    # ---------------------------------------------------------
    # Chart: area pass rates
    # ---------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    names = sorted(by_area)

    ax.bar(
        names,
        [
            rate(by_area[name]) * 100
            for name in names
        ],
        color="#3b6fd4",
    )

    ax.axhline(
        THRESHOLD * 100,
        color="red",
        linestyle="--",
        label="85% threshold",
    )

    ax.set_ylabel(
        "pass rate (%)"
    )

    ax.set_ylim(
        0,
        105,
    )

    ax.set_title(
        "Pass rate by area"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        res / "chart_areas.png",
        dpi=150,
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Chart: type pass rates
    # ---------------------------------------------------------

    areas_present = sorted(
        by_area
    )

    fig, axes = plt.subplots(
        len(areas_present),
        1,
        figsize=(
            8,
            2.6 * len(areas_present),
        ),
        squeeze=False,
    )

    for ax, area in zip(
        axes[:, 0],
        areas_present,
    ):
        types = sorted(
            case_type
            for (
                type_area,
                case_type,
            ) in by_type
            if type_area == area
        )

        ax.bar(
            types,
            [
                rate(
                    by_type[
                        (
                            area,
                            case_type,
                        )
                    ]
                )
                * 100
                for case_type in types
            ],
            color="#3b6fd4",
        )

        ax.axhline(
            THRESHOLD * 100,
            color="red",
            linestyle="--",
        )

        ax.set_ylim(
            0,
            105,
        )

        ax.set_title(
            area,
            fontsize=10,
        )

        ax.tick_params(
            axis="x",
            labelrotation=20,
            labelsize=8,
        )

    fig.tight_layout()

    fig.savefig(
        res / "chart_types.png",
        dpi=150,
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Markdown report
    # ---------------------------------------------------------

    total_cases = len(rows)

    total_pass = sum(
        1
        for row in rows
        if row["case_pass"]
    )

    md = [
        "# Results report",
        "",
        (
            f"Cases judged: {total_cases}. "
            f"Passed: {total_pass} "
            f"({total_pass / total_cases * 100:.1f}%). "
            f"Failed: {total_cases - total_pass}. "
            f"Consistency across runs: "
            f"{consistency(rows) * 100:.1f}%."
        ),
        "",
        "## Pass rate by area",
        "",
        (
            "| Area | Cases | Passed | Failed | "
            "Pass rate | Consistency |"
        ),
        (
            "| --- | --- | --- | --- | "
            "--- | --- |"
        ),
    ]

    for area, group in sorted(
        by_area.items()
    ):
        passed = sum(
            1
            for item in group
            if item["case_pass"]
        )

        md.append(
            (
                f"| {area} "
                f"| {len(group)} "
                f"| {passed} "
                f"| {len(group) - passed} "
                f"| {rate(group) * 100:.1f}% "
                f"| {consistency(group) * 100:.1f}% |"
            )
        )

    md += [
        "",
        "## Pass rate by type",
        "",
        (
            "| Area | Type | Cases | Passed | "
            "Pass rate | Meets 85% |"
        ),
        (
            "| --- | --- | --- | --- | "
            "--- | --- |"
        ),
    ]

    for (
        area,
        case_type,
    ), group in sorted(
        by_type.items()
    ):
        passed = sum(
            1
            for item in group
            if item["case_pass"]
        )

        meets = (
            "yes"
            if rate(group) >= THRESHOLD
            else "NO"
        )

        md.append(
            (
                f"| {area} "
                f"| {case_type} "
                f"| {len(group)} "
                f"| {passed} "
                f"| {rate(group) * 100:.1f}% "
                f"| {meets} |"
            )
        )

    md += [
        "",
        "## Failed cases",
        "",
        (
            "| Case | Type | Runs passed | "
            "Suggested severity |"
        ),
        (
            "| --- | --- | --- | --- |"
        ),
    ]

    for row in sorted(
        fails,
        key=lambda item: item["id"],
    ):
        md.append(
            (
                f"| {row['id']} "
                f"| {row['type']} "
                f"| {row['passes']}/{row['runs']} "
                f"| "
                f"{severity(row['case'], row['verdicts'])} "
                f"|"
            )
        )

    # ---------------------------------------------------------
    # Judge quality
    # ---------------------------------------------------------

    md += [
        "",
        "## Judge quality",
        "",
    ]

    judge_kappa = kappa(
        ab_pairs
    )

    if judge_kappa is None:
        md.append(
            (
                "Judge A and Judge B agreement: "
                "not available."
            )
        )

    else:
        agreement = (
            sum(
                1
                for a, b in ab_pairs
                if a == b
            )
            / len(ab_pairs)
        )

        md.append(
            (
                "Judge A and Judge B agreed on "
                f"{agreement * 100:.1f}% "
                f"of {len(ab_pairs)} judged responses "
                f"(Cohen's kappa {judge_kappa:.2f}). "
                "Tie-break judge was used "
                f"{tiebreaks} time(s)."
            )
        )

    # ---------------------------------------------------------
    # Self-test quality
    # ---------------------------------------------------------

    for file_name in sorted(
        glob.glob(
            str(
                res
                / "selftest_*.json"
            )
        )
    ):
        if "selftest_bad_" in file_name:
            continue

        with open(
            file_name,
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        for name, result in data.items():
            md.append(
                (
                    f"Self-test "
                    f"({file_name.split('selftest_')[-1]}), "
                    f"Judge {name} "
                    f"({result['model']}): "
                    f"accuracy "
                    f"{result['accuracy'] * 100:.1f}% "
                    f"(references passed "
                    f"{result['good_answers_passed']}/"
                    f"{result['cases']}, "
                    f"wrong answers failed "
                    f"{result['bad_answers_failed']}/"
                    f"{result['cases']})."
                )
            )

    md += [
        "",
        "![areas](chart_areas.png)",
        "",
        "![types](chart_types.png)",
        "",
    ]

    (
        res
        / "report.md"
    ).write_text(
        "\n".join(md),
        encoding="utf-8",
    )

    print(
        "\n".join(
            md[:12]
        )
    )

    print(
        (
            "\nWrote report.md, "
            "summary_by_type.csv, "
            "summary_by_area.csv, "
            "failures.csv and "
            f"2 charts to {res}"
        )
    )


if __name__ == "__main__":
    main()