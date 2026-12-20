# DupDetector AI — Feature Ticket List

**Purpose:** Convert the PRD into small, independently reviewable AI-agent tasks.  
**Rule:** One ticket = one focused task = one prompt. Do not ask the agent to implement the entire roadmap in one request.

## How to use these tickets

1. Start with T-00 repository audit.
2. Ask the agent to perform only the selected ticket.
3. Review its plan and affected files.
4. Approve the change.
5. Run the stated tests and inspect the Git diff.
6. Mark the ticket complete only after verification.
7. Do not start dependent tickets until prerequisites pass.

Statuses below started as **Not started** in the original ticket plan and are preserved as historical planning records. *(Many phases — including modularization, hybrid matching, evaluation, T-20 review/reconciliation/8 CSV exports, T-21/T-23 UI updates, T-24 UAT, and T-26 security fixes — have since been executed; consult Git history, `README.md`, and `docs/qa/` for current status.)*

## Phase 0 — Safe baseline and repository understanding

### T-00 — Repository audit and baseline report
**Priority:** P0 | **Depends on:** None | **Status:** Not started

**Prompt**
> Inspect the currently opened DupDetector AI repository without modifying any files. Report the actual folder tree, application entry point, dependency files, Python/runtime assumptions, input workflows, processing functions, model and translation configuration, similarity and clustering logic, graph and heatmap implementation, session-state/cache use, tests, and security-sensitive files. Distinguish confirmed implementation from UI-only or unverified behavior. Do not print secret values. Report the current Git status and propose a safe test command. Make no edits.

**Acceptance criteria**
- Actual structure and entry point identified.
- Feature-to-file/function map provided.
- No files changed.
- No secrets disclosed.
- Unknowns and risks listed.

### T-01 — Establish a safe baseline
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Based on the repository audit, propose a safe baseline procedure for this project. Check existing Git status, ignore rules, dependency files, and tests. Do not discard or overwrite existing user work. Identify whether a backup or commit is needed and give exact commands for my approval. Do not execute destructive commands or push anything.

**Acceptance criteria**
- Existing changes are identified and preserved.
- Ignore rules are reviewed.
- A rollback path is documented.
- No commit, reset, cleanup, or push without approval.

## Phase 1 — Verify current behavior

### T-02 — Verify manual input parsing
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Trace the existing manual text input from the Streamlit control to the analysis function. Do not change code initially. Explain how records are split, how blank lines are handled, and what happens for empty or one-record input. Add focused tests only after showing the proposed files and test cases and receiving approval.

**Acceptance criteria**
- Parsing behavior is documented from source.
- Empty, whitespace, Unicode, and one-record cases are tested.
- No unrelated UI or architecture changes.

### T-03 — Verify CSV ingestion
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Inspect the current CSV upload implementation. Identify accepted columns, encoding behavior, row filtering, empty values, malformed-file handling, and record identifiers. Do not assume a column name. Propose and, after approval, add focused tests for valid, empty, malformed, missing-column, and Unicode CSV files.

**Acceptance criteria**
- Actual CSV contract is documented.
- Edge cases are tested.
- Existing valid CSV behavior is preserved.

### T-04 — Verify PDF extraction
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Trace the existing PDF upload and PyMuPDF text extraction flow. Determine how pages and extracted text become records. Check empty, scanned/image-only, encrypted, malformed, and multi-page PDFs. Do not add OCR or change extraction behavior unless separately approved. Propose focused tests.

**Acceptance criteria**
- Actual PDF-to-record behavior is documented.
- Unsupported/scanned PDF limitations are clear.
- Errors are handled safely and tested.

### T-05 — Verify translation behavior
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Inspect the current Deep Translator integration. Identify language detection, which text is translated, how translation results are mapped to original records, and how exceptions, timeouts, and provider failures are handled. Do not switch providers or send real/private data to an external service. Propose mocked tests and explain any external data transfer.

**Acceptance criteria**
- Translation flow and limitations are documented.
- Failure paths are tested without relying on live external calls.
- Original-record mapping is preserved.

### T-06 — Verify embedding generation
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Inspect the current SentenceTransformer loading and embedding generation code. Confirm the exact model identifier, embedding dimension, input handling, caching behavior, and failure handling. Do not change models. Propose tests for valid, empty, and failed model inputs.

**Acceptance criteria**
- Model and output shape are confirmed from code/runtime.
- Cache behavior is understood.
- Tests cover invalid and normal inputs.

### T-07 — Verify cosine similarity and threshold
**Priority:** P0 | **Depends on:** T-06 | **Status:** Not started

**Prompt**
> Trace the actual cosine similarity calculation and threshold comparison. Confirm matrix shape, symmetry, diagonal behavior, handling of invalid vectors, and whether the comparison is greater-than or greater-than-or-equal. Add boundary tests only after proposing them. Do not change the threshold default without approval.

**Acceptance criteria**
- Similarity behavior is documented.
- Boundary tests cover below, equal to, and above threshold.
- Non-finite values are handled safely.

### T-08 — Verify duplicate clustering
**Priority:** P0 | **Depends on:** T-07 | **Status:** Not started

**Prompt**
> Inspect the actual duplicate clustering algorithm and trace how similarity pairs become groups. Determine whether grouping is based on connected components, a linkage method, or another implementation. Explain whether every pair in a cluster must exceed the threshold. Add tests for isolated records, pair matches, and transitive relationships. Do not replace the algorithm without approval.

**Acceptance criteria**
- Exact algorithm is identified.
- Transitive behavior is tested.
- Cluster output agrees with the implementation.

### T-09 — Verify graph and similarity matrix
**Priority:** P1 | **Depends on:** T-07, T-08 | **Status:** Not started

**Prompt**
> Trace the current NetworkX/PyVis graph and similarity matrix/heatmap generation. Confirm what nodes and edges represent, how clusters are reflected, how labels map to input records, and how empty/no-match data is handled. Check serialization and rendering. Do not redesign the UI. Propose regression tests and a manual verification procedure.

**Acceptance criteria**
- Graph and matrix reflect actual analysis results.
- Node/edge and label mapping are correct.
- Empty and no-match cases do not crash.

## Phase 2 — Security and robustness

### T-10 — Review file upload security
**Priority:** P0 | **Depends on:** T-03, T-04 | **Status:** Not started

**Prompt**
> Review CSV and PDF upload handling against `docs/03_SECURITY_AND_ACCESS.md`. Check type/content validation, size limits, temporary-file handling, unsafe rendering, malformed files, and resource exhaustion. Report findings and propose minimal fixes. Do not change limits or behavior until I approve the plan.

**Acceptance criteria**
- Risks and affected code are identified.
- Approved validation and error handling are tested.
- No unrelated upload rewrite.

### T-11 — Review secrets and repository hygiene
**Priority:** P0 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Inspect tracked files, `.gitignore`, configuration, and code for accidentally committed secrets or unsafe configuration patterns. Never print secret values; report only file/path and secret type with redaction. Do not delete files or rewrite Git history. Recommend remediation and ask before changing anything.

**Acceptance criteria**
- Secret values are not exposed.
- Ignore rules are reviewed.
- Any suspected exposure is reported with safe remediation steps.

### T-12 — Improve user-facing error handling
**Priority:** P1 | **Depends on:** T-02 through T-10 | **Status:** Not started

**Prompt**
> Identify unhandled exceptions and confusing user-facing errors in the existing input and analysis workflows. Propose a small error-handling plan that preserves useful developer diagnostics while avoiding disclosure of secrets, stack traces, filesystem paths, or uploaded text to end users. Implement only the approved focused changes and add tests.

**Acceptance criteria**
- Key failure paths show actionable messages.
- Sensitive values are not exposed.
- Tests cover the changed behavior.

## Phase 3 — UI and usability

### T-13 — Frontend visual audit
**Priority:** P1 | **Depends on:** T-00 | **Status:** Not started

**Prompt**
> Audit the existing DupDetector AI Streamlit UI against `docs/04_FRONTEND_SPECIFICATION.md`. Extract actual color/font/style values from source. Report layout, readability, responsiveness, accessibility, and consistency issues. Do not edit or redesign anything. Provide screenshot-based observations if screenshots are available.

**Acceptance criteria**
- Existing visual tokens are recorded.
- Issues are prioritized.
- No files changed.

### T-14 — Fix one approved UI usability issue
**Priority:** P2 | **Depends on:** T-13 | **Status:** Not started

**Prompt**
> Implement only this approved UI issue: [INSERT ONE SPECIFIC ISSUE]. Preserve the current light theme (`.streamlit/config.toml`), brand, layout, and working interactions. List files to change first. Do not alter processing logic or add new features. After the change, provide a manual test checklist and screenshot comparison.

**Acceptance criteria**
- Only the selected issue is addressed.
- Existing workflows still work.
- Visual regression is reviewed.

## Phase 4 — Evaluation and documentation

### T-15 — Create a labelled evaluation dataset plan
**Priority:** P1 | **Depends on:** T-07 | **Status:** Not started

**Prompt**
> Propose a small, manually reviewable labelled evaluation dataset for semantic duplicate detection. Include positive pairs, difficult negatives, paraphrases, and multilingual examples. Do not use personal or confidential data. Define labels and a reproducible evaluation procedure. Do not claim accuracy before running the evaluation.

**Acceptance criteria**
- Dataset format and labels are defined.
- Positive and negative examples are balanced enough for an initial test.
- Evaluation procedure is reproducible.

### T-16 — Calculate evaluation metrics
**Priority:** P1 | **Depends on:** T-15 | **Status:** Not started

**Prompt**
> Using the approved labelled dataset and actual model predictions, calculate precision, recall, F1-score, and false-positive/false-negative examples. State the threshold and test conditions. Do not fabricate, round misleadingly, or generalize beyond the dataset. Propose threshold changes separately; do not change defaults automatically.

**Acceptance criteria**
- Metrics are calculated from actual labels and predictions.
- Test conditions are recorded.
- Errors and limitations are explained.

### T-17 — Update project documentation from verified implementation
**Priority:** P1 | **Depends on:** T-02 through T-16 as applicable | **Status:** Not started

**Prompt**
> Compare the project documentation with the verified source code and test results. Update only statements that are supported by implementation or test evidence. Clearly label unimplemented and future features. Do not claim production readiness, persistent storage, authentication, or native multilingual embeddings unless verified.

**Acceptance criteria**
- Documentation matches tested behavior.
- Limitations are explicit.
- No unsupported feature claims remain.

## Ticket completion template

For each ticket, record:

- **Status:** Not started / In progress / Blocked / Verified
- **Files inspected:**
- **Files changed:**
- **Reason for change:**
- **Tests run and results:**
- **Manual verification:**
- **Known limitations:**
- **Git diff reviewed:** Yes / No
- **Owner approval:**

## Global instruction to attach to every coding-agent task

> Follow `docs/01_PRD.md`, `docs/02_TECHNICAL_ARCHITECTURE.md`, `docs/03_SECURITY_AND_ACCESS.md`, and `docs/04_FRONTEND_SPECIFICATION.md`. Work only on the single ticket supplied. Inspect before editing. Do not invent existing functionality, rewrite architecture, add dependencies, access unrelated files, expose secrets, or perform destructive Git/terminal actions. First report the plan and files to be changed. Wait for approval before editing. After implementation, report exact changes, tests, results, limitations, and rollback steps. Stop if the task requires scope expansion or conflicts with the documents.
