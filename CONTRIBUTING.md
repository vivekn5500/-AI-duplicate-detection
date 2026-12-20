# Contributing to DupDetector AI

Thank you for your interest in contributing to **DupDetector AI**. Keep changes small, focused, verifiable, and aligned with the project's safety and data-integrity guarantees.

## Environment Setup

- **Python:** `3.11+` (tested on `3.11.9`)
- **Setup:**

```bash
python -m venv venv
# Windows (PowerShell): .\venv\Scripts\Activate.ps1
# macOS / Linux:        source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

No `.env` file or API key is required for local development or automated tests.

## Core Design Rules (Preserve These Invariants)

1. **No silent data loss:** Unresolved review decisions default to `RETAINED`. CSV exports must satisfy `Original = Retained + Excluded` (`review_utils.validate_reconciliation`).
2. **Untrusted input safety:** Escape user-controlled text and filenames (`html_utils.escape_html`) before any HTML rendering, and preserve spreadsheet formula neutralization (`upload_utils.sanitize_csv_cell`) on CSV exports.
3. **Upload bounds:** Respect `MAX_UPLOAD_SIZE_BYTES` (`10 MB`), `MAX_PDF_PAGES` (`100`), and `MAX_RECORDS` (`1,000`) in `upload_utils.py`.
4. **Unicode preservation:** Use `text_utils.clean_text()` (NFC normalization retaining Unicode `L`/`M`/`N` and ZWJ/ZWNJ) so Hindi/Marathi Devanagari text is not corrupted.
5. **Offline/opt-in privacy:** Keep `allow_external_translation=False` by default. Never add live network dependencies to unit tests.
6. **Repository hygiene:** Never commit `venv/`, `__pycache__/`, `.env`, `.streamlit/secrets.toml`, local logs, browser profiles (`_chrome_profile*/`), `graph.html`, `app_backup.py`, or real/sensitive datasets. Use synthetic data only in tests and examples.

## Testing & Verification

Run the complete test suite before opening a pull request:

```bash
python -m unittest discover -s tests
```

Run focused checks while iterating on a single area (examples):

```bash
python -m unittest tests.test_xss_protection tests.test_csv_formula_injection
python -m unittest tests.test_in_memory_graph tests.test_graph_scalability
```

Run the offline benchmark evaluator (no external calls in default Mode A):

```bash
python run_evaluation.py --dataset eval/benchmark_pairs.json
python run_evaluation.py --dataset eval/realistic_validation_pairs.json
```

Check dependency consistency if changing `requirements.txt`:

```bash
pip check
```

## Pull Request Workflow

1. Create a focused branch for one task or fix.
2. Keep documentation (`README.md`, `docs/`) and tests aligned with behavior changes.
3. Verify zero unintended changes with `git status` and `git diff --stat`.
4. Include exact test commands and results in your PR description. Avoid claiming unexecuted manual or human UAT checks.
