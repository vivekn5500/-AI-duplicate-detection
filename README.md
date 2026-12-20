# DupDetector AI

**Multilingual AI-Based Duplicate Detection & CSV Reconciliation System**

DupDetector AI identifies duplicate and semantically similar text records across languages using Sentence-BERT embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), cosine similarity, and a rule-based hybrid critical-difference engine. It pairs detection with a human-in-the-loop review workflow, strict record-level reconciliation, and downloadable CSV reports.

## Key Features

- **Multilingual Semantic Matching** — Compares English, Hindi, Marathi, and other languages locally using `paraphrase-multilingual-MiniLM-L12-v2` (384-dimensional embeddings) and Unicode NFC normalization that preserves Devanagari marks and ZWJ/ZWNJ characters.
- **Multiple Input Sources** — UTF-8 `.csv` spreadsheets (first-column matching with full-row preservation), searchable `.pdf` documents, and pasted plain text.
- **Hybrid Critical-Difference Protection** — Checks candidate matches for conflicting identifiers, dates, numeric amounts/quantities, entities, negation/antonym polarity, actor/recipient roles, and event order before grouping them as duplicates.
- **Connected-Components Clustering** — Groups confirmed matches above the configurable similarity cutoff (default `0.75`).
- **Interactive Review & Reconciliation** — Partitions CSV results across **Confirmed Duplicates**, **Unique Records**, **Potential Matches**, and **Critical Differences** with reversible decisions. Unresolved items stay retained safely by default, enforcing `Original = Retained + Excluded`.
- **Spreadsheet-Safe CSV Exports** — Exports **8 validated CSV files** in CSV mode (and **4 read-only CSV reports** in Manual/PDF mode), prefixing formula-leading string cells (`=`, `+`, `-`, `@`, tab, or CR) with a leading apostrophe (`'`) at export time without mutating in-memory records.
- **Network Graph & Diagnostics** — Renders an in-memory PyVis similarity network (capped deterministically at `100` nodes / `250` edges for responsiveness), match cards with HTML escaping, and a full cosine similarity matrix.

## Screenshots

![DupDetector AI Upload Workspace](docs/qa/screenshots/upload_initial.png)

![DupDetector AI Multilingual Results Overview](docs/qa/screenshots/multilingual_overview.png)

*Additional screenshots (post-fix `1440px` overview and `Downloads (8)` panel) are available in [docs/qa/README.md](docs/qa/README.md).*

## Tech Stack

| Technology | Role |
|---|---|
| Python `3.11+` | Application and pipeline runtime (`3.11.9` tested) |
| Streamlit `1.57.0` | Interactive web dashboard (warm light theme) |
| Sentence Transformers `5.5.0` | Semantic embedding loader |
| `paraphrase-multilingual-MiniLM-L12-v2` | Pre-trained multilingual embedding model (384 dims) |
| Scikit-learn `1.8.0` & NumPy `2.4.4` | Cosine similarity and numerical validation |
| Pandas `3.0.3` | Tabular data handling and CSV serialization |
| NetworkX `3.6.1` & PyVis `0.3.2` | Connected-components clustering and inline graph rendering |
| PyMuPDF `1.27.2.3` | Searchable PDF text extraction |
| Deep Translator `1.11.4` & Requests `2.34.0` | Opt-in external Google Translate workflow |
| YAKE `0.7.3` | Keyword extraction |

## How It Works

1. Upload a UTF-8 `.csv` or searchable `.pdf` file, or paste text lines manually.
2. Validate file size, encoding/structure, page limits, and record count in memory.
3. Optionally translate non-English/ambiguous records into English **only** when the user enables external translation in **Advanced Settings**.
4. Normalize text with Unicode-safe `clean_text()` and generate `paraphrase-multilingual-MiniLM-L12-v2` embeddings.
5. Compute validated cosine similarities and run the 7-signal hybrid critical-difference engine.
6. Cluster matches at `score >= threshold` (default `0.75`) and separate blocked conflicts (**Critical Differences**) and borderline candidates (**Potential Matches**).
7. Review decisions interactively, confirm reconciliation (`Original = Retained + Excluded`), and download validated CSV outputs.

## Architecture Overview

DupDetector AI runs as a single-process Streamlit application (`app.py`) delegating core logic to pure-Python modules:

- **Ingestion & Safety:** `upload_utils.py` (CSV/PDF validation, limits, `CsvDataset` preservation) and `text_utils.py` (Unicode-safe `clean_text()`).
- **Detection & Clustering:** `model_utils.py`, `translation_utils.py` (opt-in), `hybrid_matching.py` (7 conflict checks), and `pipeline_utils.py` (cosine similarity & connected components).
- **Review, Exports & Visualization:** `review_utils.py` (reconciliation invariants), `export_utils.py` (CSV-safe bundles), `graph_utils.py` (deterministic subgraph cap), and `html_utils.py` (escaping & cards).
- **Evaluation & Tests:** `eval_utils.py`, `run_evaluation.py`, `eval/*.json`, and `tests/` (`36` test files).

## Exported CSV Reports

**CSV mode (8 validated exports):**

| Filename | Contents |
|---|---|
| `dupdetector_cleaned_dataset.csv` | Primary cleaned output with original columns, row order, and safe default retention |
| `dupdetector_excluded_records.csv` | Explicitly excluded rows with exclusion reason and retained reference |
| `dupdetector_confirmed_duplicate_groups.csv` | Confirmed groups, similarity scores, decisions, and kept/excluded record numbers |
| `dupdetector_unique_records.csv` | Ungrouped and unanalyzed original rows preserved intact |
| `dupdetector_potential_matches.csv` | Borderline candidate pairs without critical conflicts and review decisions |
| `dupdetector_critical_differences.csv` | Conflicting high-similarity pairs, detected signals/reasons, and decisions |
| `dupdetector_review_decision_audit.csv` | Per-record `RETAINED`/`EXCLUDED` disposition trace across all original rows |
| `dupdetector_analysis_summary.csv` | Run metrics, model name, cutoff threshold, and reconciliation verdict |

**Manual Text / PDF mode (4 read-only audit exports):** `dupdetector_duplicate_records.csv`, `dupdetector_potential_matches.csv`, `dupdetector_critical_differences.csv`, and `dupdetector_analysis_summary.csv`.

## Run Locally

**Prerequisites:** Python **`3.11+`** (tested on `3.11.9`; `pandas==3.0.3`, `networkx==3.6.1`, `scikit-learn==1.8.0`, and `numpy==2.4.4` require Python `>=3.11`). Internet access is required on the first analysis run to download `paraphrase-multilingual-MiniLM-L12-v2` (~458 MB) from Hugging Face Hub unless already cached locally.

**1. Clone the repository**

```bash
git clone https://github.com/vivekn5500/-AI-duplicate-detection.git
cd -AI-duplicate-detection
```

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Start the application**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. No `.env` file or API key is required for local execution.

## Testing & Evaluation

Run the full automated unit and Streamlit `AppTest` suite (`289` tests passing):

```bash
python -m unittest discover -s tests
```

Run the standalone offline benchmark evaluator (no external translation calls in default Mode A):

```bash
python run_evaluation.py --dataset eval/benchmark_pairs.json
python run_evaluation.py --dataset eval/realistic_validation_pairs.json
```

Pass `--allow-external-translation` only if you intentionally want Mode B to send non-English benchmark texts to Google Translate.

Measured Mode A (`original_text`, threshold `0.75`) results on the two small **synthetic** datasets in `eval/`:

| Dataset | Pairs | Semantic-Only (`0.75`) | Hybrid Engine (`0.75`) |
|---|---|---|---|
| `eval/benchmark_pairs.json` | 80 | P=0.674, R=0.725, F1=0.699 | P=1.000, R=0.775, F1=0.873 |
| `eval/realistic_validation_pairs.json` | 76 | P=0.443, R=0.675, F1=0.535 | P=1.000, R=0.775, F1=0.873 |

*Caveat:* These figures apply strictly to the repository's synthetic evaluation datasets and must not be generalized as production accuracy on arbitrary real-world corpora.

## Input Limits & Known Limitations

- **Input limits:** Up to **`10 MB`** per uploaded file, **`100` pages** per PDF, and **`1,000` records** per analysis run (UTF-8 `.csv` or searchable `.pdf`).
- **CSV matching scope:** Duplicate matching compares the **first column** only. Secondary columns are preserved intact and surfaced as differing-column badges during review, not weighted directly in similarity scoring.
- **No OCR / scanned PDFs:** Only selectable text layers inside searchable PDFs are extracted. Scanned/image-only PDFs, encrypted PDFs, `.xlsx` spreadsheets, and corrected PDF exports are not supported.
- **Cross-script transliteration:** Standard translated prose matches well offline across English, Hindi, and Marathi, but proper-noun transliteration across Latin and Devanagari scripts may require enabling opt-in Google Translate.
- **No persistent storage:** All session data lives in memory (`st.session_state`) and clears on browser refresh or server restart. No automatic field-level record merging is performed.
- **QA / UAT status:** Automated browser acceptance testing passed key safety invariants (`docs/qa/`), while formal uncoached **human participant UAT** remains marked **`INCOMPLETE`**.

## Privacy & Security

- **Local-first by default:** Uploaded CSV/PDF files and pasted text are processed in memory and are **not** written to disk by application code.
- **Opt-in external translation:** Google Translate (`deep-translator`) is disabled by default (`allow_external_translation=False`). When explicitly enabled in **Advanced Settings**, non-English/ambiguous strings are sent externally for translation.
- **Outbound model download:** First run downloads `paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face Hub without sending user records.
- See [SECURITY.md](SECURITY.md) for the threat model, upload protections, and vulnerability reporting guidance.

## Documentation & QA Evidence

- [docs/qa/README.md](docs/qa/README.md) — Curated, redacted QA/UAT reports, synthetic sample datasets, ground truths, and UI screenshots.
- [SECURITY.md](SECURITY.md) — Security controls, privacy guarantees, and reporting process.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Branching, testing, and coding standards.
- `docs/01_PRD.md` – `docs/05_FEATURE_TICKETS.md` — Historical initial planning specifications (with status notices marking superseded prototype details).

## Future Scope

- Live human participant UAT execution and UX refinements (`UAT-01`–`UAT-06` in `docs/qa/PRODUCT_ACCEPTANCE_REPORT.md`).
- Optional multi-column weighted CSV matching and `.xlsx` support.
- Decomposing `app.py` into smaller UI modules and adding structured redacted logging.
- Optional database persistence, REST API backend, and cloud deployment packaging (CPU-only PyTorch image with `>=2 GB` RAM).

## License

License selection is pending project-owner confirmation. No open-source license is granted by default until a `LICENSE` file is added.

## Author

**Vivek Neharkar** — GitHub: [@vivekn5500](https://github.com/vivekn5500)

*An MCA academic project exploring multilingual semantic text analysis, hybrid conflict protection, and human-controlled duplicate resolution.*
