# DupDetector AI — Public QA & Acceptance Documentation

This folder contains curated, redacted quality-assurance and acceptance-testing artifacts for **DupDetector AI** (`paraphrase-multilingual-MiniLM-L12-v2`, default cosine similarity threshold `0.75`).

Raw local QA workspaces (browser profiles, server logs, partial downloads, oversized PDF fixtures, and raw CDP result dumps) are intentionally excluded from Git; all original evidence remains preserved locally.

## Published Reports

| Document | Baseline | Verdict | Purpose |
|---|---|---|---|
| [PRODUCT_ACCEPTANCE_REPORT.md](PRODUCT_ACCEPTANCE_REPORT.md) | `bef69c7` (T-24) | **`INCOMPLETE`** *(automated browser UAT provisionally `ACCEPTED WITH CONDITIONS`)* | Authoritative business-user acceptance report across 4 synthetic CSV scenarios (54 records, 32 verified CSV downloads). Formally `INCOMPLETE` because live uncoached human participant UAT remains outstanding (checklist in Section 10). Documents open UX/detection items `UAT-01`–`UAT-06`. |
| [END_TO_END_QA_REPORT_T22.md](END_TO_END_QA_REPORT_T22.md) | `fe6a51e` (T-22, historical) | **`PASS WITH ISSUES`** *(pre-T-23 snapshot)* | Historical end-to-end live-browser QA report covering CSV upload/edge cases, PDF fixtures, Manual Text, session isolation, all 8 CSV exports, and `265/265` automated tests at the time. Defects `DEF-01`–`DEF-05` were subsequently addressed in T-23 (`bef69c7`). |

### T-23 Defect-Fix Verification Highlights (`bef69c7`)

Local headless Chrome verification (`qa_test_data/t23_browser_verification.json`, retained locally) confirmed the following updates after T-22:

- **`DEF-01` (Overview Grid Layout):** 6 KPI tiles align on `1` row at `1440px`, `2` rows at `900px`, and `3` rows at `390px`.
- **`DEF-02` (Templated Manual Entry False Positive):** The `"Alpha unique entry one"` / `"Beta unique entry two"` pair shifted out of `Confirmed Duplicates (0)` into `Critical Differences (1)`. *(Note: `critical_text_has_signals` was recorded as `false` in the verification JSON.)*
- **`DEF-03` (Manual & PDF Navigation):** `New Analysis`, `Review Results`, and `Download Reports` actions are present and return cleanly to the upload home screen.
- **`DEF-04` (Devanagari PDF Extraction):** Searchable Hindi and Marathi text extracted intact in the T-23 verification fixture.
- **`DEF-05` (Ragged CSV Messaging):** Upload and overview screens distinguish original header columns from preserved extra fields and label synthetic headers clearly.

*Redaction note:* Local Windows repository paths and owner-name references were replaced with `<REPO_ROOT>` in the copied reports above. Technical findings, metrics, limitations, and verdicts were left unchanged.

## Sample Synthetic Datasets (`sample_datasets/`)

All sample files are synthetic, UTF-8 encoded, and safe for public testing (email addresses in Scenario A use RFC 6761 `.example` reserved domains).

| File | Records / Columns | Purpose |
|---|---|---|
| [scenario_a_customer_database.csv](sample_datasets/scenario_a_customer_database.csv) | 14 rows / 7 cols | CRM-style customer duplicates, corporate suffix variation, ID conflicts, blank first cell, EN/HI transliteration |
| [scenario_b_product_catalogue.csv](sample_datasets/scenario_b_product_catalogue.csv) | 14 rows / 6 cols | Product SKU duplicates, synonyms, model/quantity/price differences |
| [scenario_c_invoice_transactions.csv](sample_datasets/scenario_c_invoice_transactions.csv) | 14 rows / 6 cols | Invoice ID, date, amount, negation, and status-antonym conflicts |
| [scenario_d_multilingual_records.csv](sample_datasets/scenario_d_multilingual_records.csv) | 12 rows / 4 cols | English, Hindi, and Marathi duplicates, Devanagari numerals, and city differences |
| [dataset1_business_records.csv](sample_datasets/dataset1_business_records.csv) | 22 rows / 6 cols | T-22 comprehensive business edge-case set (exact, paraphrase, numeric, date, ID, negation, role, event order, Unicode) |
| [dataset2_multilingual_records.csv](sample_datasets/dataset2_multilingual_records.csv) | 10 rows / 4 cols | T-22 cross-lingual EN/HI/MR and Unicode NFC/NFD set |

Pre-declared ground-truth expectations for Scenarios A–D live in [`sample_datasets/ground_truth/`](sample_datasets/ground_truth/):

- [scenario_a_ground_truth.json](sample_datasets/ground_truth/scenario_a_ground_truth.json)
- [scenario_b_ground_truth.json](sample_datasets/ground_truth/scenario_b_ground_truth.json)
- [scenario_c_ground_truth.json](sample_datasets/ground_truth/scenario_c_ground_truth.json)
- [scenario_d_ground_truth.json](sample_datasets/ground_truth/scenario_d_ground_truth.json)

## Curated UI Screenshots (`screenshots/`)

| Screenshot | Captured From | Shows |
|---|---|---|
| [upload_initial.png](screenshots/upload_initial.png) | T-24 UAT | Initial upload workspace (`CSV` / `PDF` / `Text`, `10 MB` cap, data-safety note) |
| [results_overview_1440.png](screenshots/results_overview_1440.png) | T-23 Verification | Post-T-23 6-tile `1440px` overview layout and ragged CSV extra-field labeling (`DEF-01` / `DEF-05`) |
| [multilingual_overview.png](screenshots/multilingual_overview.png) | T-24 UAT (Scenario D) | Local multilingual matching banner, overview metrics, and EN/HI/MR duplicate groups |
| [downloads_panel.png](screenshots/downloads_panel.png) | T-24 UAT (Scenario A) | `Downloads (8)` panel with verified reconciliation banner and primary `Cleaned Dataset` card |

## Path Reference Note

Historical references inside the copied T-22 and T-24 reports cite original workspace paths under `qa_test_data/` (kept locally). Curated copies of those datasets and selected screenshots are mapped to `sample_datasets/` and `screenshots/` in this directory.
