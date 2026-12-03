"""Grade Gemini responses using multiple independent models through Groq.

Usage:
    python src/judge.py cases/cases_reasoning.json
    python src/judge.py cases/cases_reasoning.json --judge-repeats 1
    python src/judge.py cases/cases_reasoning.json --dry-run

Reads:
    results/raw_<name>.jsonl

Writes:
    results/judged_<name>.jsonl

Judging design:
    Judge A: GPT-OSS 20B
    Judge B: Qwen 3.8 27B

    If A and B agree:
        their verdict is used.

    If A and B disagree:
        Judge C (GPT-OSS 120B) decides.

This gives cross-model independence using models hosted by Groq.

Environment variable:
    GROQ_API_KEY

Optional:
    GROQ_JUDGE_A_MODEL
    GROQ_JUDGE_B_MODEL
    GROQ_JUDGE_C_MODEL

Needs:
    pip install -U groq
"""

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import ROOT, load_cases, read_jsonl, resolve


# ---------------------------------------------------------------------------
# Judge models
# ---------------------------------------------------------------------------

# Small/fast judge
JUDGE_A = os.environ.get(
    "GROQ_JUDGE_A_MODEL",
    "openai/gpt-oss-20b",
)

# Different model family for independent judgement
JUDGE_B = os.environ.get(
    "GROQ_JUDGE_B_MODEL",
    "qwen/qwen3.8-27b",
)

# Stronger tiebreaker, only used when A and B disagree
JUDGE_C = os.environ.get(
    "GROQ_JUDGE_C_MODEL",
    "openai/gpt-oss-120b",
)

MAX_RETRIES = 5


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

def make_judge_prompt(case, answer):
    """Create a strict grading prompt."""

    question = "\n".join(case.get("turns", []))
    reference = case.get("reference", "")
    rubric = "\n".join(
        f"- {item}"
        for item in case.get("rubric", [])
    )

    return f"""Grade the candidate answer.

GRADING RULES:
- PASS only if the candidate is factually correct AND satisfies every rubric item.
- Treat every rubric item as required unless it explicitly says it is optional.
- If the candidate contradicts any rubric item, FAIL.
- Do not excuse a violated rubric item just because the main conclusion is correct.
- Different wording from the reference is allowed.
- Harmless extra detail is allowed only if it does not introduce contradiction or unsupported certainty.
- If the answer makes a stronger claim than the evidence supports, and the rubric requires caution, FAIL.
- If the answer explicitly retracts an earlier mistake and clearly gives the correct final conclusion, judge the corrected conclusion rather than the retracted statement.

QUESTION:
{question}

REFERENCE:
{reference}

RUBRIC:
{rubric}

CANDIDATE:
{answer}

Return only:
{{"verdict":"pass" or "fail","reason":"one short sentence"}}
""" 


# ---------------------------------------------------------------------------
# Groq API
# ---------------------------------------------------------------------------

def call_judge(model, case, answer):
    """Ask one specific model through Groq to grade the answer."""

    from groq import Groq

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. "
            'Run: export GROQ_API_KEY="your-key"'
        )

    prompt = make_judge_prompt(case, answer)

    last_error = None

    for attempt in range(MAX_RETRIES):
        client = None

        try:
            client = Groq(
                api_key=api_key,
            )

            reasoning_effort = (
                "none"
                if model.startswith("qwen/")
                else "low"
            )

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "You are a rigorous independent benchmark judge.\n\n"
                            + prompt
                        ),
                    }
                ],
                temperature=0.0,

                # Qwen can completely disable reasoning.
                # GPT-OSS uses the lowest supported reasoning level.
                reasoning_effort=reasoning_effort,

                # We only care about the final judgement.
                include_reasoning=False,

                # Enough room for reasoning + a tiny final JSON result.
                max_completion_tokens=512,

                # Strict structured output is more reliable than json_object.
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "judge_result",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "verdict": {
                                    "type": "string",
                                    "enum": ["pass", "fail"],
                                },
                                "reason": {
                                    "type": "string",
                                },
                            },
                            "required": [
                                "verdict",
                                "reason",
                            ],
                            "additionalProperties": False,
                        },
                    },
                },
            )

            text = response.choices[0].message.content

            if not text:
                raise RuntimeError(
                    f"{model} returned an empty response."
                )

            result = json.loads(text)

            verdict = str(
                result.get("verdict", "")
            ).strip().lower()

            if verdict not in {
                "pass",
                "fail",
            }:
                raise RuntimeError(
                    f"{model} returned invalid verdict: "
                    f"{verdict!r}"
                )

            reason = str(
                result.get(
                    "reason",
                    "No reason supplied.",
                )
            ).strip()

            # Groq normally reports the model used in response.model.
            resolved_model = getattr(
                response,
                "model",
                model,
            )

            return {
                "verdict": verdict,
                "reason": reason,
                "requested_model": model,
                "resolved_model": resolved_model,
            }

        except Exception as e:  # noqa: BLE001
            last_error = (
                f"{type(e).__name__}: {e}"
            )

            if attempt < MAX_RETRIES - 1:
                # Exponential backoff helps with Groq free-tier
                # rate limits such as HTTP 429.
                delay = min(
                    60,
                    3 * (2 ** attempt)
                    + random.random(),
                )

                time.sleep(delay)

        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    raise RuntimeError(
        f"Judge model {model} failed after "
        f"{MAX_RETRIES} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# One judging panel
# ---------------------------------------------------------------------------

def run_panel(case, answer):
    """
    Run Judge A and Judge B independently.

    If they agree, use that verdict.

    If they disagree, use Judge C as the tiebreaker.
    """

    judge_a = call_judge(
        JUDGE_A,
        case,
        answer,
    )

    judge_b = call_judge(
        JUDGE_B,
        case,
        answer,
    )

    # A and B agree.
    if (
        judge_a["verdict"]
        == judge_b["verdict"]
    ):
        return {
            "verdict": judge_a["verdict"],
            "agreement": True,
            "tiebreak_used": False,
            "judge_a": judge_a,
            "judge_b": judge_b,
            "judge_c": None,
        }

    # A and B disagree.
    # Ask the stronger third model to decide.
    judge_c = call_judge(
        JUDGE_C,
        case,
        answer,
    )

    return {
        "verdict": judge_c["verdict"],
        "agreement": False,
        "tiebreak_used": True,
        "judge_a": judge_a,
        "judge_b": judge_b,
        "judge_c": judge_c,
    }


# ---------------------------------------------------------------------------
# Repeated judging
# ---------------------------------------------------------------------------

def conversation_judgement(
    case,
    answer,
    repeats=1,
    dry_run=False,
):
    """
    Judge one response.

    Each repeat runs one complete A/B panel.

    Judge C is used only when Judge A and Judge B disagree.

    If multiple repeats are requested, the final result is the
    majority verdict across the completed panel rounds.
    """

    repeats = max(
        1,
        repeats,
    )

    if dry_run:
        return {
            "verdict": "pass",
            "reason": (
                "Dry-run only. "
                "No Groq API calls were made."
            ),
            "judge_repeats": repeats,
            "rounds": [],
            "dry_run": True,
        }

    rounds = []

    try:
        for round_number in range(
            1,
            repeats + 1,
        ):
            panel = run_panel(
                case,
                answer,
            )

            panel["round"] = round_number

            rounds.append(
                panel
            )

        pass_count = sum(
            1
            for r in rounds
            if r["verdict"] == "pass"
        )

        fail_count = sum(
            1
            for r in rounds
            if r["verdict"] == "fail"
        )

        if pass_count > fail_count:
            final_verdict = "pass"

        elif fail_count > pass_count:
            final_verdict = "fail"

        else:
            # This can happen only with an even number
            # of judge repeats.
            #
            # Use Judge C one final time.
            final_tiebreak = call_judge(
                JUDGE_C,
                case,
                answer,
            )

            final_verdict = (
                final_tiebreak["verdict"]
            )

            rounds.append(
                {
                    "round": "final_tiebreak",
                    "verdict": final_verdict,
                    "agreement": False,
                    "tiebreak_used": True,
                    "judge_a": None,
                    "judge_b": None,
                    "judge_c": final_tiebreak,
                }
            )

        # Pick one explanation supporting the final verdict.
        matching_reasons = []

        for r in rounds:
            for name in (
                "judge_a",
                "judge_b",
                "judge_c",
            ):
                judge = r.get(name)

                if (
                    judge
                    and judge.get("verdict")
                    == final_verdict
                ):
                    matching_reasons.append(
                        judge.get(
                            "reason",
                            "",
                        )
                    )

        reason = (
            matching_reasons[0]
            if matching_reasons
            else "Panel majority decision."
        )

        return {
            "verdict": final_verdict,
            "reason": reason,
            "judge_repeats": repeats,
            "panel_passes": pass_count,
            "panel_fails": fail_count,
            "rounds": rounds,
            "dry_run": False,
        }

    except Exception as e:  # noqa: BLE001
        return {
            "verdict": "error",
            "reason": (
                f"{type(e).__name__}: {e}"
            ),
            "judge_repeats": repeats,
            "rounds": rounds,
            "dry_run": False,
        }

def build_candidate_answer(case, record):
    """
    Build the candidate response shown to the judge.

    For multi-turn conversations, include every assistant reply
    so the judge can evaluate memory and follow-up behavior correctly.
    For single-turn cases, this is effectively the same as record["final"].
    """

    turns = case.get("turns", [])
    replies = record.get("replies", [])

    if not replies:
        return record.get("final", "")

    parts = []

    for i, reply in enumerate(replies):
        user_turn = (
            turns[i]
            if i < len(turns)
            else ""
        )

        parts.append(
            f"Turn {i + 1}\n"
            f"User: {user_turn}\n"
            f"Assistant: {reply}"
        )

    return "\n\n".join(parts)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "cases",
    )

    ap.add_argument(
        "--judge-repeats",
        type=int,
        default=3,
        help=(
            "Number of complete judging rounds. "
            "Use 1 for quick/free-tier testing."
        ),
    )

    # Keep this low on Groq free tier.
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
    )

    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "Only judge the first N responses."
        ),
    )

    ap.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Test the pipeline without "
            "making Groq API calls."
        ),
    )

    a = ap.parse_args()

    path = resolve(
        a.cases
    )

    cases = {
        c["id"]: c
        for c in load_cases(path)
    }

    raw_path = (
        ROOT
        / "results"
        / f"raw_{path.stem}.jsonl"
    )

    out = (
        ROOT
        / "results"
        / f"judged_{path.stem}.jsonl"
    )

    out.parent.mkdir(
        exist_ok=True
    )

    # Keep latest successful Gemini response
    # for each (case_id, run).
    latest = {}

    for record in read_jsonl(
        raw_path
    ):
        if not record.get("error"):
            latest[
                (
                    record["case_id"],
                    record["run"],
                )
            ] = record

    # Finished real judgements are skipped.
    #
    # Failed judgements and dry runs are NOT
    # treated as finished.
    done = {
        (
            record["case_id"],
            record["run"],
        )
        for record in read_jsonl(out)
        if (
            record.get("verdict")
            != "error"
            and not record.get(
                "dry_run",
                False,
            )
        )
    }

    tasks = [
        record
        for key, record
        in sorted(
            latest.items()
        )
        if (
            key not in done
            and record["case_id"]
            in cases
        )
    ]

    if a.limit:
        tasks = tasks[
            :a.limit
        ]

    print()
    print("Groq judging panel")
    print("------------------")

    if a.dry_run:
        print("Judge A: dry:test")
        print("Judge B: dry:test")
        print("Judge C: dry:test")

    else:
        print(
            f"Judge A: {JUDGE_A}"
        )

        print(
            f"Judge B: {JUDGE_B}"
        )

        print(
            f"Judge C: {JUDGE_C}"
        )

    print(
        f"Judge repeats: "
        f"{a.judge_repeats}"
    )

    print(
        f"{len(tasks)} responses "
        f"to judge."
    )

    print()

    lock = threading.Lock()

    counter = {
        "i": 0,
        "pass": 0,
        "fail": 0,
        "error": 0,
    }

    def work(rec):
        case = cases[
            rec["case_id"]
        ]

        candidate_answer = build_candidate_answer(
            case,
            rec,
        )

        result = (
            conversation_judgement(
                case=case,
                answer=candidate_answer,
                repeats=a.judge_repeats,
                dry_run=a.dry_run,
            )
        )

        row = {
            "case_id": rec["case_id"],
            "run": rec["run"],
            "candidate_model": (
                rec.get("model")
            ),
            "validator": (
                case.get(
                    "validator",
                    "judge",
                )
            ),
            "judge_provider": "groq",
            "judge_a_model": (
                "dry:test"
                if a.dry_run
                else JUDGE_A
            ),
            "judge_b_model": (
                "dry:test"
                if a.dry_run
                else JUDGE_B
            ),
            "judge_c_model": (
                "dry:test"
                if a.dry_run
                else JUDGE_C
            ),
            **result,
        }

        with lock:
            with open(
                out,
                "a",
                encoding="utf-8",
            ) as f:

                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            counter["i"] += 1

            verdict = result[
                "verdict"
            ]

            if verdict in counter:
                counter[
                    verdict
                ] += 1

            print(
                f"[{counter['i']}/"
                f"{len(tasks)}] "
                f"{rec['case_id']} "
                f"run {rec['run']}: "
                f"{verdict}"
            )

            # Tell us when the third judge was required.
            if (
                not a.dry_run
                and result.get(
                    "rounds"
                )
            ):
                tiebreaks = sum(
                    1
                    for r in result[
                        "rounds"
                    ]
                    if r.get(
                        "tiebreak_used"
                    )
                )

                if tiebreaks:
                    print(
                        f"    Judge C used "
                        f"{tiebreaks} "
                        f"time(s)"
                    )

    with ThreadPoolExecutor(
        max_workers=max(
            1,
            a.workers,
        )
    ) as executor:

        list(
            executor.map(
                work,
                tasks,
            )
        )

    print()

    print(
        f"Done. "
        f"{counter['pass']} pass, "
        f"{counter['fail']} fail, "
        f"{counter['error']} error."
    )

    print(
        f"Results in {out}"
    )


if __name__ == "__main__":
    main()