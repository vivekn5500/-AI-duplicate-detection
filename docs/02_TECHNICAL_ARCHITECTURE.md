# DupDetector AI — Technical Architecture Document

**Status:** Initial architecture baseline (historical). *Current codebase note:* core logic is modularized across root Python modules (`upload_utils.py`, `text_utils.py`, `model_utils.py`, `translation_utils.py`, `hybrid_matching.py`, `pipeline_utils.py`, `graph_utils.py`, `html_utils.py`, `review_utils.py`, `export_utils.py`, `eval_utils.py`) alongside `app.py` and `run_evaluation.py`, using `paraphrase-multilingual-MiniLM-L12-v2` and Python `3.11+`. See `README.md` for the current overview.

## 1. Architecture principles

1. Preserve the existing working application unless a verified defect requires a change.
2. Treat the checked-out repository as the source of truth for file structure, dependencies, and implementation.
3. Do not invent modules, database tables, API endpoints, environment variables, or deployment infrastructure.
4. Prefer minimal, reviewable changes over rewrites.
5. Separate confirmed current behavior from proposed future architecture.

## 2. Documented technology baseline

| Area | Documented technology | Verification required |
|---|---|---|
| Language | Python `3.11+` | Tested on Python `3.11.9` (`pandas`, `networkx`, `scikit-learn`, `numpy` require `>=3.11`). |
| UI/application runtime | Streamlit | Inspect entry point and version. |
| Data processing | Pandas, NumPy | Inspect imports and requirements. |
| Translation | Deep Translator | Confirm current implementation and provider behavior. |
| Embeddings | Sentence Transformers | Confirm model-loading code. |
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` | Confirmed in `model_utils.py` (384-dim embeddings; default threshold `0.75`). |
| Similarity | Scikit-learn cosine similarity | Confirm implementation and normalization. |
| PDF extraction | PyMuPDF (`fitz`) | Confirm extraction and page handling. |
| Graph | NetworkX and PyVis | Confirm graph construction and rendering. |
| Keyword extraction | YAKE | Confirm actual call sites and UI usage. |
| State/cache | Streamlit session state and resource cache discussed | Verify current use. |

## 3. Current high-level architecture

The documented system is a Streamlit application in which the UI and Python processing logic run within the same application. No separate backend API or persistent database is confirmed.

```text
User
  |
  v
Streamlit UI
  |
  +--> Manual text input
  +--> CSV upload --> CSV parsing
  +--> PDF upload --> PDF text extraction
                    |
                    v
              Text preparation
                    |
                    v
       Translation to English when needed
                    |
                    v
          Sentence-BERT model
                    |
                    v
             Text embeddings
                    |
                    v
          Pairwise cosine similarity
                    |
                    v
         Threshold / match processing
                    |
                    v
       Existing clustering implementation
                    |
                    v
    Tables / diagnostics / heatmap / graph
```

This is a conceptual map. Confirm the actual call sequence and module boundaries in source code before editing.

## 4. Repository structure

Do not create a replacement structure based on assumptions. First inspect the repository tree. Record the real structure here after inspection.

Expected documentation location:

```text
project-root/
  docs/
    01_PRD.md
    02_TECHNICAL_ARCHITECTURE.md
    03_SECURITY_AND_ACCESS.md
    04_FRONTEND_SPECIFICATION.md
    05_FEATURE_TICKETS.md
```

The application entry point has previously been described as `app.py`, but verify that it exists and is still the active entry point. Do not assume names or locations for other modules.

## 5. Data and persistence

### Current documented state
- No integrated persistent database is confirmed.
- Streamlit session state is temporary session-scoped application state, not durable storage.
- Do not add MySQL, PostgreSQL, SQLite, MongoDB, or another database without approval.

### Data flow
- Manual input is supplied through the UI.
- CSV content is parsed using the existing CSV workflow.
- PDF text is extracted using the existing PDF workflow.
- Prepared text is translated when required, embedded, and compared.
- Results are presented by the application.

Verify exact schemas, column names, identifiers, and record handling in the current code. Do not invent a database schema.

## 6. Configuration and environment

- Inspect `requirements.txt`, `pyproject.toml`, lock files, and runtime configuration if present.
- Preserve the existing dependency versions unless a verified compatibility or security issue requires a change.
- Do not place credentials, API keys, tokens, or personal data in source code.
- If external credentials are required, use environment variables or an approved secrets mechanism.
- Add only the environment variables actually needed by the inspected implementation.
- Never commit `.env`, local credentials, or secret-bearing configuration.
- Provide a safe `.env.example` only after identifying real configuration keys; use placeholders, never real values.

The documented local launch flow was:

```powershell
cd "<actual-project-directory>"
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Verify the actual virtual environment, dependency file, and entry point before relying on these commands.

## 7. Model lifecycle and performance

- Verify whether the SentenceTransformer model is loaded once or on each rerun.
- Use Streamlit resource caching only where compatible with the current code and tested behavior.
- Do not cache user-specific or sensitive data globally.
- Pairwise similarity for N records requires approximately N² pair comparisons; measure before optimizing.
- Do not introduce a vector database or approximate-nearest-neighbor library without a demonstrated need and approved task.

## 8. Error boundaries

Inspect and document error handling for:
- Invalid file type and oversized files.
- Empty or malformed CSV data.
- PDFs with no extractable text or scanned pages.
- Unsupported or undetected languages.
- Translation network/provider failures and rate limits.
- Model download/loading failures.
- Empty text and invalid embedding output.
- Non-finite similarity values.
- Graph serialization/rendering errors.

Errors should be actionable to the user without exposing stack traces, secrets, filesystem details, or raw sensitive content.

## 9. Testing architecture

Use the test framework already present, if any. Do not introduce a new framework without reason.

Recommended test layers:
- Unit tests for preprocessing, extraction helpers, threshold logic, and clustering.
- Integration tests for input-to-result processing.
- Regression tests for graph and heatmap output.
- Manual UI tests for Streamlit workflows.
- Security tests for upload validation and secret handling.

Use small synthetic test data. Avoid sending private uploaded content to external translation services during tests unless explicitly approved.

## 10. Architecture decision record

For every material architecture change, record:
- Decision and date.
- Problem being solved.
- Alternatives considered.
- Selected approach and rationale.
- Affected files/dependencies.
- Security/privacy implications.
- Tests and rollback approach.

## 11. Future architecture options — not approved implementation

Possible later enhancements include persistent storage, authentication, a REST API, native multilingual embedding models, vector search, report export, and container deployment. These are not part of the current architecture unless separately approved.
