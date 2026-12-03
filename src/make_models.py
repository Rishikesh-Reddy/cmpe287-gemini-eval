import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# Find the repository root from the current working directory.
ROOT = Path.cwd()

# Store generated charts and tables here.
SCREENSHOTS = ROOT / "screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)

# The required order from the project instructions.
COURSES = ["os", "dsa", "db", "net", "test", "math", "pl"]

# Read all merged case files.
case_files = sorted((ROOT / "cases").glob("cases_*.json"))

# Store every case by its ID.
all_cases = {}

# Read each JSON case file.
for case_file in case_files:
    with case_file.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    for case in cases:
        all_cases[case["id"]] = case

# Store judge results by case ID.
results = defaultdict(list)

# Read all available judged result files.
judged_files = sorted((ROOT / "results").glob("judged_*.jsonl"))

for judged_file in judged_files:
    with judged_file.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            result = json.loads(line)
            case_id = result.get("case_id")
            verdict = result.get("verdict")

            if case_id and verdict in {"pass", "fail"}:
                results[case_id].append(verdict)

# Group cases by area.
cases_by_area = defaultdict(list)

for case in all_cases.values():
    cases_by_area[case["area"]].append(case)

# Create one chart and one decision table for every area.
for area, area_cases in sorted(cases_by_area.items()):

    # Sort cases by case ID.
    area_cases.sort(key=lambda case: case["id"])

    # Get unique type codes from IDs such as ANL-DSC-1.
    type_codes = sorted(
        {
            case["id"].split("-")[1]
            for case in area_cases
            if len(case["id"].split("-")) >= 3
        }
    )

    # Create lookup by type and course.
    case_lookup = {}

    for case in area_cases:
        case_id_parts = case["id"].split("-")
        type_code = case_id_parts[1]
        course = case["course"]
        case_lookup[(type_code, course)] = case

    # Create a 3D chart.
    figure = plt.figure(figsize=(14, 10))
    axis = figure.add_subplot(111, projection="3d")

    # Draw one bar for each type/course combination.
    for x_index, type_code in enumerate(type_codes):
        for y_index, course in enumerate(COURSES):
            case = case_lookup.get((type_code, course))

            # If a cell is missing, show it as grey.
            if case is None:
                pass_rate = 0.0
                color = "grey"
            else:
                case_results = results.get(case["id"], [])

                # No result means grey.
                if not case_results:
                    pass_rate = 0.0
                    color = "grey"
                else:
                    pass_rate = sum(
                        verdict == "pass" for verdict in case_results
                    ) / len(case_results)

                    if pass_rate == 1:
                        color = "green"
                    elif pass_rate == 0:
                        color = "red"
                    else:
                        color = "orange"

            # Draw the bar.
            axis.bar3d(
                x_index,
                y_index,
                0,
                0.7,
                0.7,
                pass_rate,
                color=color,
                alpha=0.85,
            )

    # Add chart labels.
    axis.set_xlabel("Input (type)", labelpad=12)
    axis.set_ylabel("Context (course)", labelpad=12)
    axis.set_zlabel("Output (pass rate)", labelpad=12)

    axis.set_title(f"{area.upper()} Model Evaluation")

    axis.set_xticks(np.arange(len(type_codes)) + 0.35)
    axis.set_xticklabels(type_codes)

    axis.set_yticks(np.arange(len(COURSES)) + 0.35)
    axis.set_yticklabels(COURSES)

    axis.set_zlim(0, 1)

    # Save the chart.
    chart_path = SCREENSHOTS / f"model_{area}.png"
    figure.tight_layout()
    figure.savefig(chart_path, dpi=200)
    plt.close(figure)

    # Create the decision table.
    table_path = SCREENSHOTS / f"decision_table_{area}.csv"

    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "test_id",
                "context_course",
                "input_type",
                "expected_behavior",
                "validator",
                "pass_rate",
            ]
        )

        for case in area_cases:
            case_results = results.get(case["id"], [])

            if case_results:
                pass_rate = sum(
                    verdict == "pass" for verdict in case_results
                ) / len(case_results)
            else:
                pass_rate = 0.0

            type_code = case["id"].split("-")[1]

            writer.writerow(
                [
                    case["id"],
                    case["course"],
                    type_code,
                    case["reference"][:120],
                    case["validator"],
                    round(pass_rate, 3),
                ]
            )

    # Count how many of the possible 49 cells are covered.
    covered_cells = len(area_cases)

    print(
        f"{area}: {covered_cells} of 49 type-by-course cells covered"
    )

print("Model charts and decision tables created successfully.")
