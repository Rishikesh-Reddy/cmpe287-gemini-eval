"""Validate and merge case files.

  python src/check_cases.py merge RSN      merge cases/draft/RSN-*.json into cases/cases_reasoning.json, then check it
  python src/check_cases.py check cases/cases_reasoning.json
  python src/check_cases.py all            check every cases/cases_*.json

Area codes: RSN, ANL, QA, MEM, MM
Exit code is 1 when there are errors, so you can trust a green result.
"""
import glob
import json
import re
import sys
from collections import Counter, defaultdict

from common import (AREAS, COURSES, KINDS, REQUIRED_KEYS, ROOT, VALIDATORS,
                    load_json_array, resolve)

ID_RE = re.compile(r"^(RSN|ANL|QA|MEM|MM)-([A-Z]{3})-([1-7])$")


def check_cases(cases):
    errors, warnings = [], []
    seen = set()
    by_type = defaultdict(list)
    for i, c in enumerate(cases):
        label = c.get("id", f"#{i + 1}") if isinstance(c, dict) else f"#{i + 1}"
        if not isinstance(c, dict):
            errors.append(f"{label}: case is not an object")
            continue
        miss = [k for k in REQUIRED_KEYS if k not in c]
        if miss:
            errors.append(f"{label}: missing fields {miss}")
            continue
        m = ID_RE.match(str(c["id"]))
        if not m:
            errors.append(f"{label}: id must look like QA-FLS-03")
            continue
        area_code, type_code, _n = m.groups()
        area_name, types = AREAS[area_code]
        if c["id"] in seen:
            errors.append(f"{label}: duplicate id")
        seen.add(c["id"])
        if type_code not in types:
            errors.append(f"{label}: type code {type_code} is not valid for {area_code}")
            continue
        if c["area"] != area_name:
            errors.append(f"{label}: area must be '{area_name}' (found '{c['area']}')")
        if c["type"] != types[type_code]:
            errors.append(f"{label}: type must be '{types[type_code]}' (found '{c['type']}')")
        if c["course"] not in COURSES:
            errors.append(f"{label}: course must be one of {COURSES} (found '{c['course']}')")
        if c["kind"] not in KINDS:
            errors.append(f"{label}: kind must be one of {KINDS} (found '{c['kind']}')")
        turns = c["turns"]
        if not (isinstance(turns, list) and turns and all(isinstance(t, str) and t.strip() for t in turns)):
            errors.append(f"{label}: turns must be a non-empty list of non-empty strings")
        files = c["files"]
        if not isinstance(files, list):
            errors.append(f"{label}: files must be a list")
        else:
            for f in files:
                if not (ROOT / f).exists():
                    errors.append(f"{label}: image file not found: {f}")
            if area_name == "multimodal" and not files:
                errors.append(f"{label}: multimodal cases need at least one image in files")
            if area_name != "multimodal" and files:
                warnings.append(f"{label}: files given for a non-multimodal case")
        if not (isinstance(c["reference"], str) and c["reference"].strip()):
            errors.append(f"{label}: reference must be non-empty text")
        rub = c["rubric"]
        if not (isinstance(rub, list) and 3 <= len(rub) <= 5 and all(isinstance(r, str) and r.strip() for r in rub)):
            errors.append(f"{label}: rubric must be a list of 3 to 5 non-empty criteria")
        if c["validator"] not in VALIDATORS:
            errors.append(f"{label}: validator must be one of {VALIDATORS}")
        if c["validator"] in ("exact", "numeric") and "expected" not in c:
            errors.append(f"{label}: validator '{c['validator']}' needs an 'expected' field")
        if c["validator"] == "code_tests" and not c.get("tests"):
            errors.append(f"{label}: validator 'code_tests' needs a 'tests' field")
        if area_name == "multimodal" and "image" not in c["reference"].lower():
            warnings.append(f"{label}: reference should start with 'IMAGE SHOWS: ...' so the judge knows what the image contains")
        by_type[(area_code, type_code)].append(c)

    for (area_code, type_code), group in sorted(by_type.items()):
        tag = f"{area_code}-{type_code}"
        if len(group) != 7:
            errors.append(f"{tag}: needs exactly 7 cases, found {len(group)}")
        courses = Counter(g.get("course") for g in group)
        for course in COURSES:
            if courses.get(course, 0) != 1:
                errors.append(f"{tag}: needs exactly one '{course}' case (found {courses.get(course, 0)})")
        kinds = Counter(g.get("kind") for g in group)
        if len(group) == 7 and (kinds.get("core") != 4 or kinds.get("edge") != 2 or kinds.get("adversarial") != 1):
            errors.append(f"{tag}: mix must be 4 core, 2 edge, 1 adversarial (found {dict(kinds)})")

    area_codes = {k[0] for k in by_type}
    for ac in area_codes:
        n_types = len([k for k in by_type if k[0] == ac])
        if n_types != 7:
            errors.append(f"{ac}: needs all 7 types, found {n_types}")
    return errors, warnings


def report(path, cases):
    errors, warnings = check_cases(cases)
    print(f"\n{path}: {len(cases)} cases")
    for w in warnings:
        print("  warning:", w)
    for e in errors:
        print("  ERROR:", e)
    if errors:
        print(f"  -> {len(errors)} error(s). Fix them and run the check again.")
    else:
        print("  -> OK, no errors." + (f" ({len(warnings)} warning(s))" if warnings else ""))
    return not errors


def merge(area_code):
    area_code = area_code.upper()
    if area_code not in AREAS:
        sys.exit(f"Unknown area code '{area_code}'. Use one of {list(AREAS)}")
    area_name, types = AREAS[area_code]
    files = sorted(glob.glob(str(ROOT / "cases" / "draft" / f"{area_code}-*.json")))
    if not files:
        sys.exit(f"No files found: cases/draft/{area_code}-*.json")
    merged = []
    for f in files:
        try:
            part = load_json_array(f)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Cannot read {f}: {e}")
        for c in part:
            m = ID_RE.match(str(c.get("id", "")))
            if m and m.group(1) == area_code and m.group(2) in types:
                c["area"] = area_name
                c["type"] = types[m.group(2)]
            c.setdefault("files", [])
            merged.append(c)
    merged.sort(key=lambda c: str(c.get("id")))
    out = ROOT / "cases" / f"cases_{area_name}.json"
    out.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Merged {len(files)} draft file(s), {len(merged)} cases -> {out}")
    return report(out, merged)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    cmd = sys.argv[1]
    ok = True
    if cmd == "merge" and len(sys.argv) == 3:
        ok = merge(sys.argv[2])
    elif cmd == "check" and len(sys.argv) == 3:
        p = resolve(sys.argv[2])
        ok = report(p, load_json_array(p))
    elif cmd == "all":
        for f in sorted(glob.glob(str(ROOT / "cases" / "cases_*.json"))):
            ok = report(f, load_json_array(f)) and ok
    else:
        print(__doc__)
        sys.exit(2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
