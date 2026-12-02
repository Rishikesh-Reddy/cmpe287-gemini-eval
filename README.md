# CMPE 287 Group 9: Gemini evaluation harness

Folders: cases/ (case files), cases/draft/ (one file per type while drafting), images/, results/, screenshots/, src/ (scripts).

Setup (once, per person):
    pip install google-genai anthropic openai pillow networkx matplotlib pygments gTTS pydub librosa soundfile numpy albumentations

Keys (Rishikesh and Samarth need these; set in the terminal you run scripts from):
    Mac/Linux:  export GEMINI_API_KEY=...   export ANTHROPIC_API_KEY=...   export OPENAI_API_KEY=...
    Windows PowerShell:  $env:GEMINI_API_KEY="..."   $env:ANTHROPIC_API_KEY="..."   $env:OPENAI_API_KEY="..."

Pipeline (run from the repo root):
    python src/check_cases.py merge RSN                  merge drafts of one area into cases/cases_<area>.json and validate
    python src/check_cases.py all                        validate every case file
    python src/run.py cases/cases_reasoning.json         ask Gemini (3 runs per case)
    python src/selftest.py cases/cases_reasoning.json    test the judge (known good vs known wrong answers)
    python src/judge.py cases/cases_reasoning.json       grade every response automatically
    python src/report.py                                 tables, charts, failures into results/

Add --dry-run to run.py, judge.py and selftest.py to test the pipeline without any API calls.
Add --limit 5 to try only a few cases. Everything can be stopped and restarted safely.
