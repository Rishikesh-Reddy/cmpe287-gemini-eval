"""Run test cases against Gemini through the API.

  python src/run.py cases/cases_reasoning.json
  python src/run.py cases/cases_reasoning.json --runs 1 --limit 5      (quick test)
  python src/run.py cases/cases_reasoning.json --dry-run               (no API calls, tests the pipeline)

Writes results/raw_<casefile name>.jsonl  (one line per case per run).
Safe to stop and start again: finished runs are skipped.

Needs: pip install google-genai      and the GEMINI_API_KEY environment variable.
Optional environment variables: GEMINI_MODEL (default gemini-2.5-flash), SLEEP (seconds between calls, default 0.5)
"""
import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from common import ROOT, load_cases, read_jsonl, resolve

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
SLEEP = float(os.environ.get("SLEEP", "0.5"))


class GeminiChat:
    def __init__(self):
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client()
        self.chat = self.client.chats.create(model=MODEL)

    def send(self, text, image_paths=()):
        parts = []

        for p in image_paths:
            mime = "image/png" if str(p).lower().endswith(".png") else "image/jpeg"
            parts.append(
                self.types.Part.from_bytes(
                    data=(ROOT / p).read_bytes(),
                    mime_type=mime,
                )
            )

        parts.append(text)
        return self.chat.send_message(parts).text or ""

    def close(self):
        self.client.close()


class DryChat:
    def send(self, text, image_paths=()):
        return f"[dry-run reply to: {text[:60]}]"


def run_case(case, run_idx, dry):
    """Send all turns of a case in order in ONE fresh chat. Images go with the first turn."""
    last_error = None

    for attempt in range(5):
        chat = None

        try:
            chat = DryChat() if dry else GeminiChat()

            replies = []

            for i, turn in enumerate(case["turns"]):
                replies.append(
                    chat.send(
                        turn,
                        case["files"] if i == 0 else ()
                    )
                )
                time.sleep(SLEEP)

            return {
                "case_id": case["id"],
                "run": run_idx,
                "model": MODEL,
                "replies": replies,
                "final": replies[-1],
                "error": None,
                "time": datetime.now(timezone.utc).isoformat(),
            }

        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 2 ** attempt * 3 + random.random()))

        finally:
            if chat is not None and not dry:
                chat.close()

    return {
        "case_id": case["id"],
        "run": run_idx,
        "model": MODEL,
        "replies": [],
        "final": "",
        "error": last_error,
        "time": datetime.now(timezone.utc).isoformat(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--ids", default="", help="comma-separated case ids to run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    path = resolve(a.cases)
    cases = load_cases(path)
    if a.ids:
        wanted = {x.strip() for x in a.ids.split(",")}
        cases = [c for c in cases if c["id"] in wanted]
    if a.limit:
        cases = cases[:a.limit]
    out = ROOT / "results" / f"raw_{path.stem}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {
        (r["case_id"], r["run"])
        for r in read_jsonl(out)
        if not r.get("error")
        and not r.get("dry_run", False)
    }
    tasks = [(c, r) for c in cases for r in range(1, a.runs + 1) if (c["id"], r) not in done]
    print(f"{len(cases)} cases x {a.runs} runs; {len(tasks)} to do, {len(done)} already done. Model: {MODEL}")

    lock = threading.Lock()
    counter = {"n": 0, "err": 0}

    def work(task):
        case, r = task
        rec = run_case(case, r, a.dry_run)
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counter["n"] += 1
            counter["err"] += 1 if rec["error"] else 0
            print(f"[{counter['n']}/{len(tasks)}] {case['id']} run {r}" + (f"  ERROR {rec['error']}" if rec["error"] else ""))

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(work, tasks))
    print(f"Done. {counter['n']} runs written to {out}, {counter['err']} with errors (run the same command again to retry errors).")


if __name__ == "__main__":
    main()
