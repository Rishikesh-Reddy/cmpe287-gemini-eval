"""Build the results report from everything in results/.

  python src/report.py

Reads cases/cases_*.json and results/judged_*.jsonl (and results/selftest_*.json if present).
Writes into results/:
  report.md              tables you can paste into the D2(B) report
  summary_by_type.csv    pass rate per area and type
  summary_by_area.csv    pass rate per area
  failures.csv           every failed case with a suggested severity
  chart_areas.png, chart_types.png
A case PASSES when the majority of its runs pass. Consistency = all runs gave the same verdict.
Severity is a first guess: Critical = a checkable answer was wrong; High = memory/context failure or a failed
adversarial case; Medium = everything else. Review it before putting it in the report.
"""
import csv
import glob
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import AREAS, ROOT, load_cases, read_jsonl  # noqa: E402

THRESHOLD = 0.85


def kappa(pairs):
    """Cohen's kappa for two raters over 'pass'/'fail' pairs."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    pa = sum(1 for a, _ in pairs if a == "pass") / n
    pb = sum(1 for _, b in pairs if b == "pass") / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def severity(case, verdicts):
    if case["validator"] in ("exact", "numeric", "code_tests"):
        return "Critical"
    if case["area"] == "memory" or case["kind"] == "adversarial":
        return "High"
    return "Medium"


def main():
    res = ROOT / "results"
    cases = {}
    for f in sorted(glob.glob(str(ROOT / "cases" / "cases_*.json"))):
        for c in load_cases(f):
            cases[c["id"]] = c
    judged = defaultdict(list)
    ab_pairs = []
    tiebreaks = 0
    total_judged = 0
    for f in sorted(glob.glob(str(res / "judged_*.jsonl"))):
        latest = {}
        for r in read_jsonl(f):
            latest[(r["case_id"], r["run"])] = r
        for (cid, _run), r in latest.items():
            if cid in cases and r["verdict"] in ("pass", "fail"):
                judged[cid].append(r)
                total_judged += 1
                if r.get("source") == "judge":
                    ja, jb = r.get("judge_a"), r.get("judge_b")
                    if ja and jb and ja["verdict"] in ("pass", "fail") and jb["verdict"] in ("pass", "fail"):
                        ab_pairs.append((ja["verdict"], jb["verdict"]))
                    tiebreaks += 1 if r.get("tiebreak") else 0
    if not judged:
        raise SystemExit("No judged results found in results/. Run run.py and judge.py first.")

    rows = []
    for cid, runs in judged.items():
        c = cases[cid]
        passes = sum(1 for r in runs if r["verdict"] == "pass")
        case_pass = passes * 2 > len(runs)
        rows.append({"id": cid, "area": c["area"], "type": c["type"], "course": c["course"],
                     "kind": c["kind"], "validator": c["validator"], "runs": len(runs),
                     "passes": passes, "case_pass": case_pass,
                     "consistent": passes in (0, len(runs)), "case": c, "verdicts": runs})

    by_type, by_area = defaultdict(list), defaultdict(list)
    for r in rows:
        by_type[(r["area"], r["type"])].append(r)
        by_area[r["area"]].append(r)

    def rate(group):
        return sum(1 for g in group if g["case_pass"]) / len(group)

    def cons(group):
        return sum(1 for g in group if g["consistent"]) / len(group)

    with open(res / "summary_by_type.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["area", "type", "cases", "passed", "failed", "pass_rate", "consistency", "meets_85pct"])
        for (area, typ), g in sorted(by_type.items()):
            p = sum(1 for x in g if x["case_pass"])
            w.writerow([area, typ, len(g), p, len(g) - p, f"{rate(g):.3f}", f"{cons(g):.3f}", rate(g) >= THRESHOLD])
    with open(res / "summary_by_area.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["area", "cases", "passed", "failed", "pass_rate", "consistency"])
        for area, g in sorted(by_area.items()):
            p = sum(1 for x in g if x["case_pass"])
            w.writerow([area, len(g), p, len(g) - p, f"{rate(g):.3f}", f"{cons(g):.3f}"])
    fails = [r for r in rows if not r["case_pass"]]
    with open(res / "failures.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "area", "type", "course", "kind", "passes_of_runs", "suggested_severity", "judge_reason"])
        for r in sorted(fails, key=lambda x: x["id"]):
            reason = ""
            for v in r["verdicts"]:
                ja = v.get("judge_a") or {}
                if v["verdict"] == "fail" and ja.get("reason"):
                    reason = ja["reason"]
                    break
            w.writerow([r["id"], r["area"], r["type"], r["course"], r["kind"],
                        f"{r['passes']}/{r['runs']}", severity(r["case"], r["verdicts"]), reason])

    # charts
    fig, ax = plt.subplots(figsize=(7, 4))
    names = sorted(by_area)
    ax.bar(names, [rate(by_area[n]) * 100 for n in names], color="#3b6fd4")
    ax.axhline(THRESHOLD * 100, color="red", linestyle="--", label="85% threshold")
    ax.set_ylabel("pass rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Pass rate by area")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res / "chart_areas.png", dpi=150)
    plt.close(fig)

    areas_present = [a for a in sorted(by_area)]
    fig, axes = plt.subplots(len(areas_present), 1, figsize=(8, 2.6 * len(areas_present)), squeeze=False)
    for ax, area in zip(axes[:, 0], areas_present):
        types = sorted(t for (a, t) in by_type if a == area)
        ax.bar(types, [rate(by_type[(area, t)]) * 100 for t in types], color="#3b6fd4")
        ax.axhline(THRESHOLD * 100, color="red", linestyle="--")
        ax.set_ylim(0, 105)
        ax.set_title(area, fontsize=10)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(res / "chart_types.png", dpi=150)
    plt.close(fig)

    # markdown report
    total_cases = len(rows)
    total_pass = sum(1 for r in rows if r["case_pass"])
    md = ["# Results report", "",
          f"Cases judged: {total_cases}. Passed: {total_pass} ({total_pass / total_cases * 100:.1f}%). "
          f"Failed: {total_cases - total_pass}. Consistency across runs: {cons(rows) * 100:.1f}%.", "",
          "## Pass rate by area", "", "| Area | Cases | Passed | Failed | Pass rate | Consistency |",
          "| --- | --- | --- | --- | --- | --- |"]
    for area, g in sorted(by_area.items()):
        p = sum(1 for x in g if x["case_pass"])
        md.append(f"| {area} | {len(g)} | {p} | {len(g) - p} | {rate(g) * 100:.1f}% | {cons(g) * 100:.1f}% |")
    md += ["", "## Pass rate by type", "", "| Area | Type | Cases | Passed | Pass rate | Meets 85% |",
           "| --- | --- | --- | --- | --- | --- |"]
    for (area, typ), g in sorted(by_type.items()):
        p = sum(1 for x in g if x["case_pass"])
        md.append(f"| {area} | {typ} | {len(g)} | {p} | {rate(g) * 100:.1f}% | {'yes' if rate(g) >= THRESHOLD else 'NO'} |")
    md += ["", "## Failed cases", "", "| Case | Type | Runs passed | Suggested severity |", "| --- | --- | --- | --- |"]
    for r in sorted(fails, key=lambda x: x["id"]):
        md.append(f"| {r['id']} | {r['type']} | {r['passes']}/{r['runs']} | {severity(r['case'], r['verdicts'])} |")
    md += ["", "## Judge quality", ""]
    k = kappa(ab_pairs)
    if k is None:
        md.append("Judge A and Judge B agreement: not available (second judge was not used).")
    else:
        agree = sum(1 for a, b in ab_pairs if a == b) / len(ab_pairs)
        md.append(f"Judge A and Judge B agreed on {agree * 100:.1f}% of {len(ab_pairs)} judged responses "
                  f"(Cohen's kappa {k:.2f}). Tie-break judge was used {tiebreaks} time(s).")
    for f in sorted(glob.glob(str(res / "selftest_*.json"))):
        if "selftest_bad_" in f:
            continue
        data = json.loads(open(f, encoding="utf-8").read())
        for name, r in data.items():
            md.append(f"Self-test ({f.split('selftest_')[-1]}), Judge {name} ({r['model']}): "
                      f"accuracy {r['accuracy'] * 100:.1f}% (references passed {r['good_answers_passed']}/{r['cases']}, "
                      f"wrong answers failed {r['bad_answers_failed']}/{r['cases']}).")
    md += ["", "![areas](chart_areas.png)", "", "![types](chart_types.png)", ""]
    (res / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:12]))
    print(f"\nWrote report.md, summary_by_type.csv, summary_by_area.csv, failures.csv and 2 charts to {res}")


if __name__ == "__main__":
    main()
