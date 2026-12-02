"""Grade Gemini's responses automatically.

  python src/judge.py cases/cases_reasoning.json
  python src/judge.py cases/cases_reasoning.json --judge-repeats 1     (faster and cheaper)
  python src/judge.py cases/cases_reasoning.json --dry-run             (no API calls, tests the pipeline)

Reads results/raw_<name>.jsonl (made by run.py), writes results/judged_<name>.jsonl.
Safe to stop and start again: finished runs are skipped.

Checkable cases (exact, numeric, code_tests) are decided by code. Open-ended cases (judge) are graded by
Judge A and Judge B (different companies); if they disagree, Judge C decides.
Needs: pip install anthropic openai   and ANTHROPIC_API_KEY (and OPENAI_API_KEY for the second judge).
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import judging
from common import ROOT, load_cases, read_jsonl, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--judge-repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.dry_run:
        judging.JUDGE_A = judging.JUDGE_B = judging.JUDGE_C = "dry:test"
    path = resolve(a.cases)
    cases = {c["id"]: c for c in load_cases(path)}
    raw_path = ROOT / "results" / f"raw_{path.stem}.jsonl"
    out = ROOT / "results" / f"judged_{path.stem}.jsonl"
    # keep the latest good record for each (case, run)
    latest = {}
    for r in read_jsonl(raw_path):
        if not r.get("error"):
            latest[(r["case_id"], r["run"])] = r
    done = {(r["case_id"], r["run"]) for r in read_jsonl(out) if r.get("verdict") != "error"}
    tasks = [r for k, r in sorted(latest.items()) if k not in done and r["case_id"] in cases]
    if a.limit:
        tasks = tasks[:a.limit]
    print(f"Judge A: {judging.JUDGE_A} | Judge B: {judging.JUDGE_B if judging.judge_available(judging.JUDGE_B) else 'NOT AVAILABLE (set OPENAI_API_KEY)'} | Judge C: {judging.JUDGE_C}")
    print(f"{len(tasks)} responses to judge.")

    lock = threading.Lock()
    n = {"i": 0}

    def work(rec):
        case = cases[rec["case_id"]]
        res = judging.conversation_judgement(case, rec["final"], a.judge_repeats)
        row = {"case_id": rec["case_id"], "run": rec["run"], "validator": case["validator"], **res}
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n["i"] += 1
            print(f"[{n['i']}/{len(tasks)}] {rec['case_id']} run {rec['run']}: {res['verdict']}")

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(work, tasks))
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    main()
