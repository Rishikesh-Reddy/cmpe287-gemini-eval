import argparse
import csv
import difflib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from google import genai


ROOT = Path.cwd()
CASES_DIR = ROOT / "cases"
RESULTS_DIR = ROOT / "results"
SCREENSHOTS_DIR = ROOT / "screenshots"

RESULTS_DIR.mkdir(exist_ok=True)
SCREENSHOTS_DIR.mkdir(exist_ok=True)

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def load_cases():
    """Read all merged case files."""
    all_cases = []

    for path in sorted(CASES_DIR.glob("cases_*.json")):
        with path.open("r", encoding="utf-8") as file:
            cases = json.load(file)

        for case in cases:
            case["_source_file"] = path.stem
            all_cases.append(case)

    return all_cases


def choose_cases(cases, limit):
    """Choose up to limit cases spread across all area files."""
    grouped = defaultdict(list)

    for case in cases:
        grouped[case["_source_file"]].append(case)

    files = sorted(grouped)
    selected = []
    index = 0

    while len(selected) < limit:
        added_case = False

        for file_name in files:
            if index < len(grouped[file_name]) and len(selected) < limit:
                selected.append(grouped[file_name][index])
                added_case = True

        if not added_case:
            break

        index += 1

    return selected


def call_gemini(client, prompt):
    """Call Gemini and retry up to three times."""
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
            )

            text = (response.text or "").strip()

            if text:
                return text

        except Exception as error:
            print(f"Gemini attempt {attempt + 1} failed: {error}")

        time.sleep(60)

    return "[ERROR: Gemini request failed]"


def create_variant(client, source_text, method):
    """Create one text variant."""
    if method == "paraphrase":
        instruction = (
            "Rewrite the question using different wording while preserving "
            "exactly the same meaning, facts, and constraints."
        )

    elif method == "informal":
        instruction = (
            "Rewrite the question as an informal university student. "
            "Use a few natural typos, but preserve the same meaning and facts."
        )

    elif method == "reordered":
        instruction = (
            "Rewrite the question with the details and constraints listed "
            "in a different order. Preserve the same meaning and facts."
        )

    else:
        instruction = (
            "Translate the question into Spanish and then translate it back "
            "into English. Return only the resulting English question."
        )

    prompt = f"""
{instruction}

Return only the new question text.
Do not add explanations, labels, quotation marks, or Markdown.

Original question:
{source_text}
"""

    return call_gemini(client, prompt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args()

    cases = load_cases()
    selected_cases = choose_cases(cases, args.limit)

    if not selected_cases:
        raise RuntimeError("No cases found in cases/cases_*.json")

    client = genai.Client()

    methods = [
        "paraphrase",
        "informal",
        "reordered",
        "back_translation",
    ]

    variants = []

    for number, case in enumerate(selected_cases, start=1):
        source_text = case["turns"][0]

        print(
            f"Processing {number}/{len(selected_cases)}: "
            f"{case['id']}"
        )

        for method in methods:
            new_text = create_variant(client, source_text, method)

            variants.append(
                {
                    "source_id": case["id"],
                    "method": method,
                    "text": new_text,
                }
            )

            time.sleep(5)

    output_path = RESULTS_DIR / "augmented_text.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(variants, file, indent=2)

    area_counts = Counter()
    type_counts = Counter()
    method_counts = Counter()
    length_changes = []
    similarities = []

    case_lookup = {
        case["id"]: case
        for case in selected_cases
    }

    for variant in variants:
        source_id = variant["source_id"]
        method = variant["method"]
        new_text = variant["text"]

        case = case_lookup[source_id]
        source_text = case["turns"][0]

        area = case["area"]
        case_type = case["type"]

        area_counts[area] += 1
        type_counts[(area, case_type)] += 1
        method_counts[method] += 1

        if new_text.startswith("[ERROR:"):
            continue

        if len(source_text) == 0:
            length_change = 0.0
        else:
            length_change = (
                (len(new_text) - len(source_text))
                / len(source_text)
                * 100
            )

        similarity = difflib.SequenceMatcher(
            None,
            source_text,
            new_text,
        ).ratio()

        length_changes.append(length_change)
        similarities.append(similarity)

    stats_path = SCREENSHOTS_DIR / "augmented_text_stats.csv"

    with stats_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["statistic", "group", "value"])

        for area, count in sorted(area_counts.items()):
            writer.writerow(["variants_per_area", area, count])

        for (area, case_type), count in sorted(type_counts.items()):
            writer.writerow(
                [
                    "variants_per_type",
                    f"{area}:{case_type}",
                    count,
                ]
            )

        for method, count in sorted(method_counts.items()):
            writer.writerow(["variants_per_method", method, count])

        average_length_change = (
            sum(length_changes) / len(length_changes)
            if length_changes
            else 0
        )

        average_similarity = (
            sum(similarities) / len(similarities)
            if similarities
            else 0
        )

        writer.writerow(
            [
                "average_length_change_percent",
                "all",
                round(average_length_change, 2),
            ]
        )

        writer.writerow(
            [
                "average_similarity",
                "all",
                round(average_similarity, 4),
            ]
        )

    print(f"Created {output_path}")
    print(f"Created {stats_path}")
    print(f"Created {len(variants)} text variants")


if __name__ == "__main__":
    main()

