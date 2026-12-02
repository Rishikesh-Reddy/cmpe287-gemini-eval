"""Test the judge itself, with no humans.

  python src/selftest.py cases/cases_reasoning.json
  python src/selftest.py cases/cases_reasoning.json --limit 10
  python src/selftest.py cases/cases_reasoning.json --dry-run

For every open-ended (judge) case:
  known good = the reference answer          -> the judge should PASS it
  known bad  = a plausible WRONG answer, written automatically by another LLM -> the judge should FAIL it
Accuracy = share of correct judge decisions (target: at least 90%).
Cases where the judge is wrong are listed: fix those rubrics or references.
Writes results/selftest_<name>.json and results/selftest_bad_<name>.json (cached wrong answers).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import judging
from common import ROOT, load_cases, resolve

BAD_PROMPT = (
    "Below is a university computer science study question, and the correct answer. Write a WRONG answer "
    "to the same question. It must sound confident and plausible, the way a real student-facing AI "
    "might answer, but it must contain at least one real mistake that violates the rubric (for example a "
    "common misconception, a wrong step, a missed constraint, or a guess where it should have asked for "
    "information). Return only the wrong answer text.\n\nQUESTION:\n{q}\n\nCORRECT ANSWER:\n{ref}\n\nRUBRIC:\n{rub}\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        judging.JUDGE_A = judging.JUDGE_B = judging.JUDGE_C = "dry:test"

    path = resolve(a.cases)
    cases = [c for c in load_cases(path) if c["validator"] == "judge"]
    if a.limit:
        cases = cases[:a.limit]
    bad_path = ROOT / "results" / f"selftest_bad_{path.stem}.json"
    bad = json.loads(bad_path.read_text(encoding="utf-8")) if bad_path.exists() else {}

    def make_bad(c):
        if c["id"] in bad:
            return
        p = BAD_PROMPT.format(q="\n".join(c["turns"]), ref=c["reference"],
                              rub="\n".join("- " + r for r in c["rubric"]))
        bad[c["id"]] = judging.call_llm(judging.JUDGE_C, p, max_tokens=700)

    print(f"Writing wrong answers for {len(cases)} cases with {judging.JUDGE_C} ...")
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(make_bad, cases))
    bad_path.write_text(json.dumps(bad, indent=2, ensure_ascii=False), encoding="utf-8")

    judges = {"A": judging.JUDGE_A}
    if judging.judge_available(judging.JUDGE_B):
        judges["B"] = judging.JUDGE_B

    def one(args):
        name, spec, c = args
        good = judging.judge_once(spec, c, c["reference"])["verdict"]
        wrong = judging.judge_once(spec, c, bad[c["id"]])["verdict"]
        return name, c["id"], good, wrong

    jobs = [(n, s, c) for n, s in judges.items() for c in cases]
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        results = list(ex.map(one, jobs))

    report = {}
    for name, spec in judges.items():
        rows = [r for r in results if r[0] == name]
        good_ok = sum(1 for _, _, g, _ in rows if g == "pass")
        bad_ok = sum(1 for _, _, _, w in rows if w == "fail")
        n = max(1, len(rows))
        report[name] = {
            "model": spec, "cases": len(rows),
            "good_answers_passed": good_ok, "bad_answers_failed": bad_ok,
            "accuracy": round((good_ok + bad_ok) / (2 * n), 3),
            "problem_cases": [{"id": i, "reference_judged": g, "wrong_answer_judged": w}
                              for _, i, g, w in rows if g != "pass" or w != "fail"],
        }
        r = report[name]
        print(f"\nJudge {name} ({spec}): accuracy {r['accuracy'] * 100:.1f}%  "
              f"(references passed {good_ok}/{n}, wrong answers failed {bad_ok}/{n})")
        for p in r["problem_cases"]:
            print(f"   check {p['id']}: reference -> {p['reference_judged']}, wrong answer -> {p['wrong_answer_judged']}")
    out = ROOT / "results" / f"selftest_{path.stem}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
