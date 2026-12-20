# DupDetector AI — Complete End-to-End QA Report (T-22)

> **Historical Context Note:** This report is a preserved pre-T-23 snapshot (`fe6a51e`, `265/265` automated tests passing at the time). Subsequent T-23 fixes (`bef69c7`) addressed `DEF-01`–`DEF-05` in local browser verification; see [README.md](README.md) for T-23 verification highlights and [PRODUCT_ACCEPTANCE_REPORT.md](PRODUCT_ACCEPTANCE_REPORT.md) for the later T-24 business acceptance report.

**Date:** 2026-12-15  
**Scope:** Testing-only end-to-end validation of DupDetector AI across live Streamlit (`http://localhost:8501` / `8502`) via real headless Google Chrome CDP (`qa_test_data/`) and the automated unit/AppTest regression suite (`tests/`).  
**Code Changes During QA:** None (application source code, model configuration, threshold, and `app_backup.py` left untouched; no Git commits or pushes made during QA).

---

## 1. Environment and Version

| Item | Observed Value |
|---|---|
| Project Directory | `<REPO_ROOT>` *(redacted local path)* |
| Git Branch & HEAD | `baseline/t01-safe-checkpoint` @ `fe6a51e` |
| Git Status (pre/post QA) | Tracked source files clean; `app_backup.py` untouched; QA artifacts isolated in untracked `qa_test_data/` |
| Python Version | `Python 3.11.9` (`.\venv\Scripts\python.exe`) |
| Streamlit Version | `1.57.0` |
| Real Browser Used | Headless Google Chrome controlled via Chrome DevTools Protocol (CDP) |
| Model & Threshold | `paraphrase-multilingual-MiniLM-L12-v2` (384 dims), Similarity threshold `0.75`, hybrid conflict detection, connected-components clustering |
| Startup Health | `http://127.0.0.1:8501/_stcore/health` returned `ok`; zero startup exceptions in `qa_test_data/logs/streamlit_phase_a.log`, `streamlit_csv_e2e.log`, and `streamlit_pdf_manual_sess.log` |

---

## 2. Testing Methodology

1. **Phase A (Startup & UI Inspection):** Started live `streamlit run app.py` and attached real headless Chrome via CDP; verified health endpoint, initial upload workspace, `Help`, `Advanced Options`, `CSV matching info`, and `Advanced Settings` (threshold `0.75`).
2. **Phases B–F (Live Chrome CSV E2E):** Uploaded realistic Business, Multilingual, and Edge-case CSVs through the actual `<input type="file">` control, executed `Find Duplicates` with the real local `paraphrase-multilingual-MiniLM-L12-v2` model, inspected every results tab, exercised all interactive review actions, verified live progress and reconciliation counters, clicked all 8 `Download ... (CSV)` buttons in Chrome to save real downloads into `qa_test_data/downloads/`, and verified every downloaded CSV with Python `csv.reader`.
3. **Phases D (Potential Matches), G (PDF), H (Manual Text), I (Session & Recovery):** Exercised Potential Matches interactive controls, all 9 PDF fixtures, 5 Manual Text scenarios (including prefilled default check, empty input, single record, multilingual batch, repeated runs), workflow switching (`CSV -> PDF -> Text`), invalid-after-valid recovery, and stale-state isolation in live Chrome (`port 8502`).
4. **Phase J (Regression Suite):** Executed the complete `unittest` suite (`.\venv\Scripts\python.exe -m unittest discover -s tests -v`).

---

## 3. Test Datasets Created

All fixtures were generated in `qa_test_data/` by `qa_test_data/generate_qa_fixtures.py`:

### CSV Datasets (`qa_test_data/csv/`)
- **`dataset1_business_records.csv`** (22 rows, 6 columns: `Description, Account_ID, Department, Amount, Status, Notes`):
  - Exact duplicate (#1, #2), semantic paraphrase (#3, #4), clearly distinct (#5, #6), numeric amount difference (#7, #8: USD 1200 vs 4800), date difference (#9, #10: March 15 2026 vs September 20 2026), identifier difference (#11, #12: INV-1042 vs INV-9981), negation difference (#13, #14: approved vs not approved), actor/role reversal (#15, #16: Alice->Bob vs Bob->Alice), event order reversal (#17, #18), empty non-first cells (#19), blank first-column cell (#20), long description (#21), Unicode (`Café & Müller GmbH — €500 résumé translation fee`, #22).
- **`dataset2_multilingual_records.csv`** (10 rows, 4 columns: `Text, Language, Topic, Reference`):
  - Cross-lingual equivalents in English (#1), Hindi (#2), Marathi (#3); Hindi exact duplicate (#4, #5); unique Marathi record (#6); Hindi numeric difference (`500` vs `9500`, #7, #8); Unicode NFC vs NFD (`Café`, #9, #10).
- **`dataset3_*` Edge Cases (10 files):**
  - `dataset3_single_record.csv`, `dataset3_header_only.csv`, `dataset3_empty.csv`, `dataset3_duplicate_headers.csv`, `dataset3_empty_headers.csv`, `dataset3_extra_columns.csv`, `dataset3_quoted_newlines_long_special.csv`, `dataset3_malformed_quoting.csv`, `dataset3_invalid_encoding.csv`, `dataset3_binary_data.csv`.

### PDF Fixtures (`qa_test_data/pdf/`)
- `pdf1_searchable_duplicates.pdf` (5 lines: duplicate + amount conflict + unique)
- `pdf2_searchable_unique.pdf` (3 unique lines)
- `pdf3_multilingual.pdf` (English + Unicode Latin-1 + Devanagari via PyMuPDF `insert_htmlbox`)
- `pdf4_empty.pdf` (blank page, 0 text)
- `pdf5_scanned_image_only.pdf` (embedded raster image, 0 text layer)
- `pdf6_encrypted.pdf` (AES-256 password-protected)
- `pdf7_corrupt.pdf` (malformed `%PDF-1.4` payload)
- `pdf8_over_page_limit.pdf` (101 pages > 100-page limit)
- `pdf9_oversized.pdf` (> 10 MB upload limit)

---

## 4. Upload Test Results (Phase B)

| File | Upload Validation Result | Preview / Record Count | Status |
|---|---|---|---|
| `dataset1_business_records.csv` | `Valid UTF-8 CSV` | `21 record(s) ready · 6 col(s)` (22 original rows; 1 blank first cell preserved) | PASS |
| `dataset2_multilingual_records.csv` | `Valid UTF-8 CSV` | `10 record(s) ready · 4 col(s)` | PASS |
| `dataset3_single_record.csv` | `Valid UTF-8 CSV` | `1 record(s) ready · 2 col(s)`; ran cleanly to 1 Unique Record, 0 pending | PASS |
| `dataset3_header_only.csv` | Blocked cleanly | `"The uploaded CSV file contains no data rows."` | PASS |
| `dataset3_empty.csv` | Blocked cleanly | `"The uploaded CSV file is empty."` | PASS |
| `dataset3_duplicate_headers.csv` | `Valid UTF-8 CSV` | `2 record(s) ready · 3 col(s)`; ran to 1 Confirmed Duplicate Group | PASS |
| `dataset3_empty_headers.csv` | `Valid UTF-8 CSV` | `2 record(s) ready · 3 col(s)`; ran to 2 Unique Records | PASS |
| `dataset3_extra_columns.csv` | `Valid UTF-8 CSV` | `2 record(s) ready · 4 col(s)` (padded with synthetic `Column 3`, `Column 4`; no data lost — see DEF-05) | PASS (Minor Note) |
| `dataset3_quoted_newlines_long_special.csv` | `Valid UTF-8 CSV` | `4 record(s) ready · 2 col(s)`; HTML/script escaped safely; ran to 1 group + 2 unique | PASS |
| `dataset3_malformed_quoting.csv` | Blocked cleanly | `"Unable to parse the CSV file. Please check that it is properly formatted."` | PASS |
| `dataset3_invalid_encoding.csv` | Blocked cleanly | `"The uploaded CSV file must be valid UTF-8 encoded text."` | PASS |
| `dataset3_binary_data.csv` | Blocked cleanly | `"The uploaded CSV file appears to be binary or corrupted."` | PASS |

---

## 5. Detection Test Results (Phase C)

### Dataset 1 (`dataset1_business_records.csv`) — Threshold `0.75`

| Scenario | Records | Actual Classification | Hybrid / Cosine Score | Notes | Status |
|---|---|---|---|---|---|
| Exact duplicate | #1 vs #2 | Confirmed Duplicate Group #1 | `1.00 / 1.00` | Exact match on first column; differing cols highlighted (`Account_ID, Department, Status, Notes`) | PASS |
| Different wording, same meaning | #3 vs #4 | Confirmed Duplicate Group #2 | `0.81 / 0.81` | Semantic match above `0.75` | PASS |
| Completely different content | #5, #6, #19, #21, #22 | Unique Records | `< 0.75` | Blank first-cell row #20 preserved separately as unanalyzed original row | PASS |
| Different amount | #7 vs #8 (`USD 1200` vs `4800`) | Critical Difference #5 | `0.63 / 0.93` | `numeric_difference: 1200 != 4800` | PASS |
| Different date | #9 vs #10 (`March 15 2026` vs `September 20 2026`) | Critical Difference #4 | `0.60 / 0.95` | `date_difference: 2026-03-15 != 2026-09-20` | PASS |
| Different identifier | #11 vs #12 (`INV-1042` vs `INV-9981`) | Critical Difference #1 | `0.64 / 0.99` | `identifier_difference: code:inv-1042 != code:inv-9981` | PASS |
| Negation difference | #13 vs #14 (`approved` vs `not approved`) | Critical Difference #6 | `0.48 / 0.83` | `negation_polarity_difference: affirmative != negated` | PASS |
| Different actor / role | #15 vs #16 (`Alice->Bob` vs `Bob->Alice`) | Critical Difference #2 | `0.64 / 0.99` | `relationship_role_difference: alice -> bob != bob -> alice` | PASS |
| Different event order | #17 vs #18 (`order before invoice` vs `invoice before order`) | Critical Difference #3 | `0.63 / 0.98` | `event_order_difference` detected cleanly | PASS |

### Dataset 2 (`dataset2_multilingual_records.csv`) — Multilingual Results
- **Cross-lingual EN/HI/MR Group #1 (#1, #2, #3):** Grouped cleanly (`0.88–0.95` cosine across English, Hindi, Marathi).
- **Hindi Exact Duplicate Group #2 (#4, #5):** Grouped (`1.00`).
- **Unicode NFC vs NFD Group #3 (#9, #10):** Grouped (`1.00`) without breaking UTF-8 text.
- **Hindi Numeric Difference (#7 vs #8, `500` vs `9500`):** Blocked as Critical Difference #1 (`Hybrid 0.55 / Cosine 0.85`, `numeric_difference: 500 != 9500`).
- **Marathi Unique Record (#6):** Retained in Unique Records.

### Observed False Positive / Threshold Note (Manual Text Repeated Run)
- `"Alpha unique entry one"` vs `"Beta unique entry two"` scored `0.76` (just above `0.75`) and was grouped as a Confirmed Duplicate (`CONFIRMED DUPLICATE (0.76)`) because word-form numbers (`one`/`two`) and Greek-letter names (`Alpha`/`Beta`) are not treated as critical numeric/identifier differences by the hybrid rules (recorded as **DEF-02**).

---

## 6. Review Feature Results (Phase D)

| Category | Verified Actions in Real Chrome | Status |
|---|---|---|
| **Confirmed Duplicates** | Verified group/record counts, full original rows, differing-column badges, technical match details, `Keep this record (#1)`, `Keep multiple records` (`#1, #2`), `Keep all records`, `These are not duplicates`, changing decisions, and leaving Group #2 undecided. | PASS |
| **Unique Records** | Verified #5, #6, #19, #21, #22 plus unanalyzed blank-first-cell row #20 rendered with original columns and `"Retained by default"`. | PASS |
| **Potential Matches** | Verified on `dataset3_extra_columns.csv` (70% similarity pair): `Confirm as duplicates` + `Keep Record #1`, `Reject the match`, `Leave for later`, and changing decision to `Confirm as duplicates and keep Record #2`. | PASS |
| **Critical Differences** | Verified on Dataset 1 Alert #1 (`#11` vs `#12`): `Keep both records separately`, `Treat as duplicates — keep Record #12`, changing decision to `keep Record #11`, and leaving Alerts #2–#6 undecided. | PASS |

---

## 7. Data Safety & Reconciliation Results (Phase E)

- **Zero items requiring review:** Verified on `dataset3_single_record.csv` and `dataset3_empty_headers.csv` (`0 of 0 item(s) completed`, `No items to review`, all rows retained).
- **All items pending (0%):** Dataset 1 initial state showed `0% (0 of 8 item(s) decided · 8 pending)` and `Reconciled & ready to download — 22 retained + 0 excluded`.
- **Partial decisions & changing saved decisions:** Live counters updated accurately (`12%` 1/8 -> `21 retained + 1 excluded`, changing to Keep multiple/Keep all/Not duplicates -> `22 retained + 0 excluded`, Critical #1 Keep B/Keep A -> `25%` 2/8 with `20 retained + 2 excluded`).
- **All decisions completed (100%):** Verified on `dataset3_extra_columns.csv` (`100% (1 of 1 item(s) decided · 0 pending)`, `All Decisions Complete`, `1 retained + 1 excluded`).
- **Separation of Review Progress vs Reconciliation Status:** Confirmed clearly separated in the overview readiness panel (`Review Progress` vs `Data Safety Status: Reconciled & ready to download`). Pending decisions never block downloads.
- **Reconciliation-Failure Blocking:** Cannot be triggered organically via valid UI actions because reconciliation invariants pass for all valid runs; verified via automated `AppTest` fault-injection tests (`tests/test_t21c_downloads_ux.py` and `tests/test_csv_cleaning_and_exports.py`).

---

## 8. Eight Download Verification Results (Phase F)

All 8 files were downloaded through real Chrome clicks on the `Downloads (8)` tab after Dataset 1 review (`Group #1 Keep #1` -> excludes #2; `Critical #1 Keep #11` -> excludes #12; 6 items left pending) and inspected with Python `csv.reader`:

| Filename | Exists & UTF-8-SIG | Observed Rows | Verified Content Check | Status |
|---|---|---|---|---|
| `dupdetector_cleaned_dataset.csv` | Yes (1,892 B) | 20 rows + 6 original headers | Retains all 20 non-excluded rows (including Group #2 unresolved, Alerts #2–#6 unresolved, Unique #5/#6/#19/#21/#22, blank-first-cell #20, and Unicode `Café & Müller GmbH — €500`); excludes #2 and #12; original row order intact. | PASS |
| `dupdetector_excluded_records.csv` | Yes (592 B) | 2 rows + 10 headers | Contains only Record #2 (`Excluded from confirmed duplicate group #1 (user kept Record #1)`, ref `Record #1`) and Record #12 (`Excluded in critical difference #1 after explicit user decision to keep Record #11`, ref `Record #11`) with all original columns. | PASS |
| `dupdetector_confirmed_duplicate_groups.csv` | Yes (952 B) | 2 rows + 14 headers | Group 1 Resolved (`Keep one selected record`, Retained `1`, Excluded `2`); Group 2 `Unresolved (Retained by Default)` (`3, 4` retained). | PASS |
| `dupdetector_unique_records.csv` | Yes (1,436 B) | 6 rows + 10 headers | Records #5, #6, #19, #20 (`Unanalyzed Original Row`), #21 (long text intact), #22 (Unicode intact). | PASS |
| `dupdetector_potential_matches.csv` | Yes (198 B) | 0 rows + 14 headers | Valid header-only CSV matching 0 potential matches in Dataset 1. | PASS |
| `dupdetector_critical_differences.csv` | Yes (2,783 B) | 6 rows + 14 headers | Alert #1 (`Treat as Duplicates (Keep Record #11)`, Retained `11`), Alerts #2–#6 (`Unresolved (Both Retained Separately)`). | PASS |
| `dupdetector_review_decision_audit.csv` | Yes (6,154 B) | 22 rows + 10 headers | Accounts for every original record `1..22` exactly once (`20 RETAINED + 2 EXCLUDED`), matching `cleaned` + `excluded` rows. | PASS |
| `dupdetector_analysis_summary.csv` | Yes (698 B) | 17 metrics + 2 headers | `Total Records Analyzed=22`, `Retained Records=20`, `Excluded Records=2`, `Unresolved Review Decisions=6`, `Reconciliation Status=Verified (Original = Retained + Excluded)`, `Similarity Cutoff Threshold=0.75`, `Embedding Model=paraphrase-multilingual-MiniLM-L12-v2`. | PASS |

Also verified the dedicated `Download Reports` page renders the identical 4-section hierarchy (`Final Dataset`, `Excluded Records`, `Review Reports`, `Audit & Summary`).

---

## 9. PDF Workflow Results (Phase G)

| PDF Fixture | Validation / Behavior Observed | Status |
|---|---|---|
| `pdf1_searchable_duplicates.pdf` | Extracted 5 lines; 4 tabs (`Confirmed Duplicates (1)`, `Potential Matches (0)`, `Critical Differences (1)`, `Advanced Analysis`); 4 read-only CSV reports available on `Download Reports`. | PASS |
| `pdf2_searchable_unique.pdf` | Extracted 3 lines; `0` groups, `0` potential matches, `0` critical differences. | PASS |
| `pdf3_multilingual.pdf` | English duplicate & Unicode Latin-1 extracted cleanly; Devanagari text split into broken glyph fragments by PyMuPDF extraction of `insert_htmlbox` fallback font (**DEF-04**). | PASS (Limitation Noted) |
| `pdf4_empty.pdf` | Blocked cleanly: `"No extractable text was found in the PDF. Scanned or image-only PDFs are not supported."` | PASS |
| `pdf5_scanned_image_only.pdf` | Blocked cleanly: `"No extractable text was found in the PDF. Scanned or image-only PDFs are not supported."` (no OCR claimed). | PASS |
| `pdf6_encrypted.pdf` | Blocked cleanly: `"Encrypted or password-protected PDF files are not supported."` | PASS |
| `pdf7_corrupt.pdf` | Blocked cleanly: `"Unable to read the PDF file. It may be malformed or corrupted."` | PASS |
| `pdf8_over_page_limit.pdf` | Blocked cleanly: `"The uploaded PDF has 101 pages, exceeding the 100-page limit."` | PASS |
| `pdf9_oversized.pdf` | Blocked cleanly by uploader size check: `"Error: File must be 10.0MB or smaller."` | PASS |

---

## 10. Manual Text Workflow Results (Phase H)

- **Prefilled default observation:** Switching to `Text` pre-populates the textarea with 288 characters of default sample records (`_DEFAULT_SAMPLE_RECORDS`).
- **Empty input (after clearing):** Blocked cleanly with `"No records to analyze yet. Upload a valid CSV or PDF file, or enter text lines in Manual Text."`
- **Single record:** Ran cleanly (`1` record analyzed, `0` pairs, no crash).
- **Realistic multilingual + special chars + long records (9 lines):** Found 2 Confirmed Duplicate Groups (exact English + cross-lingual EN/HI `0.95`), 1 Potential Match, 0 Critical Differences; XSS payload `<script>alert(1)</script>` escaped safely; 4 report downloads presented on `Download Reports`.
- **Repeated manual run:** Second run completely replaced first manual run with zero stale data carryover (note **DEF-02** false positive on `"Alpha unique entry one"` vs `"Beta unique entry two"` at `0.76`).

---

## 11. Session, Navigation, and Recovery Results (Phase I)

- **Uploading Dataset 2 after Dataset 1:** Completely replaced Dataset 1 state; zero `"Acme Corp"` leakage; fresh review decisions initialized.
- **Switching CSV -> PDF -> Text:** No CSV state leaked into Manual Text or PDF results (`4 tabs` rendered instead of CSV's `5 tabs`).
- **Invalid CSV after valid CSV run:** After running `dataset3_single_record.csv`, uploading `dataset3_malformed_quoting.csv` and clicking `Find Duplicates` cleared/blocked results cleanly on the upload screen with `"Unable to parse the CSV file"` and zero stale results shown.
- **Recovery after error:** Uploading `dataset3_duplicate_headers.csv` after the error immediately recovered and produced valid results.
- **Navigation persistence:** Review decisions persisted across tab switching and `Download Reports` <-> `← Back to Results`. (Hard browser refresh starts a new Streamlit WebSocket session, as expected for in-memory session state.)

---

## 12. Regression Test Results (Phase J)

Command: `.\venv\Scripts\python.exe -m unittest discover -s tests -v`  
Result: **`Ran 265 tests in 90.293s — OK`** (0 failures, 0 errors, 0 modifications to tests or source code).

---

## 13. Actual Browser Verification Evidence

Live headless Chrome screenshots saved in `qa_test_data/screenshots/`:
- `phase_a_home.png`, `phase_a_help.png`, `phase_a_advanced_settings.png`
- `phase_b_dataset1_uploaded.png`
- `phase_c_dataset1_overview.png`, `phase_c_confirmed_duplicates.png`, `phase_c_unique_records.png`, `phase_c_potential_matches.png`, `phase_c_critical_differences.png`, `phase_c_dataset2_multilingual.png`
- `phase_d_group1_keep1.png`, `phase_d_potential_initial.png`, `phase_d_potential_keep2.png`, `phase_d_critical_decision.png`
- `phase_f_downloads_tab.png`, `phase_f_downloads_page.png`
- `phase_g_pdf1_results.png`, `phase_g_pdf1_downloads.png`
- `phase_h_manual_results.png`, `phase_h_manual_downloads.png`

Real browser downloads saved in `qa_test_data/downloads/` (all 8 CSVs) and server/browser logs in `qa_test_data/logs/`.

---

## 14. Defect Register

| Defect ID | Phase | Feature | Steps to Reproduce | Expected Result | Actual Result | Severity | Evidence | Suspected Cause & Recommended Fix |
|---|---|---|---|---|---|---|---|---|
| **DEF-01** | Phase C / UI Layout | Results Overview Grid | View CSV `Analysis Results` at `1440x1000` desktop width (`dataset1` or `dataset2`). | 6 overview tiles align symmetrically (e.g., 6-in-a-row or 3x2 grid). | 5 tiles appear on row 1 and the 6th tile (`Pending Decisions`) wraps alone onto row 2. | Low | `phase_c_dataset1_overview.png`, `phase_c_dataset2_multilingual.png` | `.overview-grid` uses `repeat(auto-fit, minmax(175px, 1fr))` inside Streamlit's centered container width; use `repeat(3, minmax(0, 1fr))` or `repeat(6, ...)` with media breakpoints. |
| **DEF-02** | Phase C / H | Detection / Hybrid Rules | Analyze `"Alpha unique entry one"` and `"Beta unique entry two"` at threshold `0.75`. | Distinct templated entries with differing identifier words (`Alpha`/`Beta`) and number words (`one`/`two`) should not be auto-grouped as confirmed duplicates. | Scored `0.76 >= 0.75` and grouped as `CONFIRMED DUPLICATE (0.76)` without conflict warning. | Low | `qa_pdf_manual_session_results.json` (`repeated_manual_no_stale_leak`) | `paraphrase-multilingual-MiniLM-L12-v2` assigns high similarity to shared structure (`unique entry`), while hybrid checks only parse digit numerals, not spelled-out numbers (`one` vs `two`). Document or extend hybrid lexical/number-word checks in a future task. |
| **DEF-03** | Phase H / I | Manual & PDF Results Header Navigation | Run Manual Text or PDF analysis and inspect top-right action buttons on `Analysis Results`. | Consistent quick action to start a `New Analysis` matching CSV results (`[New Analysis] [Download Reports]`). | Header shows `[Review Results] [Download Reports]` with no `New Analysis` button; users must click logo, `Advanced Options -> Reset Current Results`, or `Download Reports -> New Analysis`. | Low | `phase_h_manual_results.png`, `phase_g_pdf1_results.png` | `app.py` renders `New Analysis` only when `ctx["csv_dataset"] is not None`; expose `New Analysis` consistently for Manual/PDF too if desired. |
| **DEF-04** | Phase G | PDF Multilingual Devanagari Extraction | Upload `pdf3_multilingual.pdf` generated with `insert_htmlbox` fallback font. | Clean line-level extraction of Hindi text. | PyMuPDF `get_text()` splits Devanagari vowel/glyph runs into fragmented lines (`"मास"`, `"ɛ क का"`, `"ù"`), causing spurious grouping of fragments. | Low | `qa_pdf_manual_session_results.json` (`pdf3_multilingual.pdf`) | Inherent PDF font/ToUnicode text-layer encoding behavior in PyMuPDF extraction; depends on PDF producer embedding proper Unicode ToUnicode maps. |
| **DEF-05** | Phase B | CSV Extra-Columns Messaging | Upload `dataset3_extra_columns.csv` (2-column header, 4-column data row). | Preserve extra cells while clearly informing user that synthetic columns were added. | App preserves all 4 cells via synthetic `Column 3`/`Column 4` headers, but overview caption states `"4 column(s) preserved unchanged"`. | Low | `phase_d_potential_keep2.png`, `qa_csv_e2e_results.json` | `upload_utils.py` normalizes jagged rows safely; clarify UI label when rows exceed header column count. |

---

## 15. Unsupported or Untested Features

- **Reconciliation-Failure Download Blocking in Unmodified Live UI:** Not directly triggered in the live browser binary because the unmodified application enforces valid reconciliation on every valid CSV run; verified via automated `AppTest` mock fault injection (`test_reconciliation_failure_blocks_all_downloads_everywhere` and `test_app_download_results_section_and_blocked_reconciliation_ui`).
- **External Google Translate Opt-In (`allow_external_translation=True`):** Not tested against live external Google Translate network APIs during this QA cycle (tested offline/local multilingual matching only).
- **OCR / Scanned PDFs & Corrected PDF Export:** Explicitly unsupported by design and confirmed blocked with clear error messaging.
- **Browser-Refresh Persistence:** Hard browser reload (`F5`) resets in-memory Streamlit session state (expected Streamlit architecture; not persisted to disk/DB).

---

## 16. Overall QA Verdict

**Verdict: PASS WITH ISSUES**

DupDetector AI successfully passed complete end-to-end verification in a live Streamlit + headless Google Chrome session across upload validation, real-model semantic and multilingual duplicate detection, hybrid critical-difference protection, interactive review decisions, record-level reconciliation, all 8 CSV downloads, PDF validation/analysis, Manual Text analysis, and session recovery, alongside `265 / 265` passing automated tests. Five minor/low-severity defects and edge-case behaviors (**DEF-01** through **DEF-05**) were observed and documented above without blocking core data safety or primary user workflows.
