# DupDetector AI — Product Acceptance Testing (UAT) Report

**Test Type:** Product Acceptance Testing (UAT) — Testing-Only Phase (No Source Code Changes)  
**Target Branch / Commit:** `baseline/t01-safe-checkpoint` @ `bef69c7`  
**Local Project Path:** `<REPO_ROOT>` *(redacted local path)*  
**UAT Workspace:** `qa_test_data/uat/`  
**Overall Acceptance Verdict:** **INCOMPLETE** *(Live human participant UAT execution is outstanding; across automated real-browser business UAT, the core workflow reaches a provisional **ACCEPTED WITH CONDITIONS** level once human validation and targeted UX/detection fixes are completed.)*

---

## 1. Product Scope Tested

This UAT evaluated **DupDetector AI** strictly from the perspective of an ordinary business employee with no background in AI, embeddings, cosine similarity, or machine learning.

**In-Scope Workflows & Capabilities:**
- Initial upload screen, plain-language guidance, CSV preview, and analysis launch.
- Full-row preservation across multi-column business CSV files with first-column matching (`CSV matching info`).
- Multilingual semantic matching (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, cosine similarity threshold `0.75`, connected-components clustering) combined with hybrid critical-difference checks.
- Review workflow across **Confirmed Duplicates**, **Unique Records**, **Potential Matches**, and **Critical Differences**.
- User decision persistence, progress tracking, reconciliation safety (`Original records = Retained records + Excluded records`), and default retention of unresolved items.
- Download hierarchy and all **8 CSV exports** under **Downloads (8)**.

**Not Executed in Live UAT Run (Documented Separately in Section 12):**
- Interactive Searchable PDF and Manual Text journeys were covered in prior QA (`T-22`/`T-23`); T-24 focused specifically on end-to-end CSV business scenarios A–D and human usability.
- Opt-in external Google Translate toggle in **Advanced Settings** (tested in local offline semantic mode as shipped by default).
- Live uncoached test with a real non-technical human participant (no human employee was present; Section 10 provides a ready-to-run checklist).

---

## 2. Environment and Browser

| Component | Observed Value |
|---|---|
| Operating System | Windows |
| Python Environment | `.\venv\Scripts\python.exe` — Python `3.11.9` |
| Web Framework | Streamlit `1.57.0` (served locally at `http://127.0.0.1:8504`) |
| Embedding Engine | `sentence-transformers` `5.5.0` (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dims) |
| Similarity Threshold | `0.75` (default configuration unchanged) |
| Real Browser Used | Google Chrome `159.0.8154.58` (headless CDP automation via `playwright`/CDP on port `9225` at `1440×900`) |
| Git State During UAT | Clean tracked working tree at `bef69c7`; untracked `app_backup.py` and `qa_test_data/` left untouched |

> **Verification Honesty Note:** Every UI state, review decision, and file download in Scenarios A–D was executed through the real running Streamlit UI in headless Google Chrome. Chrome downloads landed directly in scenario-specific folders under `qa_test_data/uat/downloads/` and UI screenshots were captured under `qa_test_data/uat/screenshots/`. No real external human participant executed the checklist during this session.

---

## 3. Business Datasets Created

Four synthetic business CSV datasets (54 total records across all four files) and corresponding ground-truth JSON specifications were created cleanly in `qa_test_data/uat/`:

| Scenario | Dataset File | Records | Columns | Business Context & Test Coverage |
|---|---|---|---|---|
| **A** | `qa_test_data/uat/datasets/scenario_a_customer_database.csv` | 14 (13 with text, 1 blank first cell) | 7 (`Customer_Summary`, `Customer_ID`, `Contact_Name`, `Email`, `Phone`, `City`, `Notes`) | Exact duplicates, same account phrased differently (`Pvt Ltd` vs omitted), different orgs/cities, different client IDs (`CUST-401` vs `CUST-889`), uncertain clinic/diagnostics overlap, missing optional contact fields, blank first cell (`#12`), English + Hindi transliterated client (`#13`–`#14`). |
| **B** | `qa_test_data/uat/datasets/scenario_b_product_catalogue.csv` | 14 | 6 (`Product_Description`, `SKU`, `Category`, `Quantity`, `Unit_Price_USD`, `Vendor`) | Exact repeat SKU descriptions (`#1`–`#2`), synonym product wording (`Wireless` vs `Cordless`, `#3`–`#4`), differing printer models (`LJ-400` vs `LJ-520`, `#5`–`#6`), pack quantities (`500` vs `2500`, `#7`–`#8`), prices (`USD 120` vs `USD 240`, `#9`–`#10`), similar pantry drinkware (`Water Bottle 750ml` vs `Coffee Travel Mug 350ml`, `#11`–`#12`), unique items (`#13`, `#14`). |
| **C** | `qa_test_data/uat/datasets/scenario_c_invoice_transactions.csv` | 14 | 6 (`Transaction_Description`, `Invoice_No`, `Posting_Date`, `Amount_USD`, `Payment_Status`, `Department`) | Duplicate hosting invoice (`#1`–`#2`), differing invoice IDs (`INV-2041` vs `INV-2098`, `#3`–`#4`), differing due dates (`March 15 2026` vs `June 15 2026`, `#5`–`#6`), differing amounts (`USD 450` vs `USD 1850`, `#7`–`#8`), negation (`was approved` vs `was not approved`, `#9`–`#10`), status antonym (`completed` vs `pending`, `#11`–`#12`), unique records (`#13`, `#14`). |
| **D** | `qa_test_data/uat/datasets/scenario_d_multilingual_records.csv` | 12 | 4 (`Record_Text`, `Language`, `Category`, `Branch`) | Cross-lingual English + Hindi + Marathi 3-way duplicate (`#1`–`#3`), English + Hindi server maintenance duplicate (`#4`–`#5`), Hindi approval vs rejection (`स्वीकृत` vs `अस्वीकृत`, `#6`–`#7`), Marathi quantity difference (`५००` vs `२५००`, `#8`–`#9`), Marathi city difference (`मुंबई` vs `नागपूर`, `#10`–`#11`), unique Marathi safety record (`#12`). |

Ground-truth references were saved prior to execution in `qa_test_data/uat/ground_truth/scenario_{a,b,c,d}_ground_truth.json`.

---

## 4. Ground-Truth Expectations

Each dataset documented expected confirmed duplicate pairs, expected different records requiring a critical-difference safeguard, expected unique records, and ambiguous cases:

- **Scenario A (Customer Database):**
  - Expected duplicate pairs: `(1, 2)`, `(3, 4)`, `(13, 14)`
  - Expected distinct pairs with critical differences: `(5, 6)` (different organizations/cities), `(7, 8)` (different client IDs `CUST-401` vs `CUST-889`)
  - Uncertain (requires human review): `(9, 10)` (`Horizon Healthcare Clinic` vs `Horizon Healthcare Diagnostics`, differing contacts/phones)
  - Expected unique/unanalyzed records: `#11`, `#12` (blank first cell)
- **Scenario B (Product Catalogue):**
  - Expected duplicate pairs: `(1, 2)`, `(3, 4)`
  - Expected distinct pairs with critical differences/non-duplicates: `(5, 6)`, `(7, 8)`, `(9, 10)`, `(11, 12)`
  - Expected unique records: `#13`, `#14`
- **Scenario C (Invoices & Transactions):**
  - Expected duplicate pairs: `(1, 2)`
  - Expected distinct pairs with critical differences: `(3, 4)`, `(5, 6)`, `(7, 8)`, `(9, 10)`, `(11, 12)`
  - Expected unique records: `#13`, `#14`
- **Scenario D (Multilingual Records):**
  - Expected duplicate pairs: `(1, 2)`, `(1, 3)`, `(2, 3)`, `(4, 5)`
  - Expected distinct pairs requiring warning/separation: `(6, 7)`, `(8, 9)`, `(10, 11)`
  - Expected unique record: `#12`

---

## 5. Detection Quality Results

### 5.1 Aggregate Confirmed-Duplicate & Conflict Catch Metrics

| Scenario | Tabs Produced (`Confirmed / Unique / Potential / Critical / Downloads`) | Confirmed Duplicates TP | FP | FN | Precision | Recall | Critical / Non-Match Pairs Flagged in Critical Differences |
|---|---|---|---|---|---|---|---|
| **A — Customer DB** | `2 / 4 / 0 / 3 / 8` | 1 | 0 | 2 | **1.000** | **0.333** | `2/2` (`(5,6)`, `(7,8)` caught; plus `(3,4)` over-flagged; uncertain `(9,10)` grouped) |
| **B — Product Catalogue** | `2 / 2 / 1 / 3 / 8` | 2 | 0 | 0 | **1.000** | **1.000** | `3/4` (`(5,6)`, `(7,8)`, `(9,10)` in Critical Differences; `(11,12)` safely in Potential Matches at `0.6442`) |
| **C — Invoices & Txns** | `1 / 2 / 0 / 5 / 8` | 1 | 0 | 0 | **1.000** | **1.000** | `5/5` (all 5 conflicting pairs caught accurately) |
| **D — Multilingual** | `2 / 3 / 1 / 1 / 8` | 4 | 0 | 0 | **1.000** | **1.000** | `1/3` (`(10,11)` caught; `(6,7)` in Potential Matches `0.6878`; `(8,9)` unique at cosine `0.7407`) |
| **Overall (Scenarios A–D)** | — | **8** | **0** | **2** | **1.000** | **0.800** | **11/14** in Critical Differences; remaining 3 kept safely separate (2 in Potential Matches, 1 in Unique Records) |

### 5.2 Business-Scenario Detection Analysis

1. **Zero False Merges / Zero Unsafe Auto-Exclusions (`Precision = 1.000`):** Across all 4 scenarios, not a single genuinely conflicting pair (different amounts, dates, invoice IDs, model numbers, negation, or cities) was misclassified into **Confirmed Duplicates**. Even uncertain pair `(9, 10)` in Scenario A showed differing columns clearly and retained all rows until explicitly reviewed.
2. **Scenario A Recall Gap (`0.333`) — Legal Suffix Over-Flagging `(3, 4)`:**
   - `"Northstar Logistics Pvt Ltd primary corporate freight account in Pune"` vs `"Northstar Logistics corporate freight customer account located in Pune"` scored strong semantic similarity (`0.8999`), yet was demoted to **Critical Differences** (`Hybrid 0.5999`) because `entity_difference` compared normalized organization strings verbatim (`org:northstar logistics pvt ltd != org:northstar logistics`). For a CRM employee, stripping/normalizing common legal suffixes (`Pvt Ltd`, `Ltd`, `Inc`, `LLP`)—or surfacing them as a minor note rather than a blocking red alert—would align much better with business expectations.
3. **Scenario A Recall Gap (`0.333`) — Cross-Script Brand Transliteration `(13, 14)`:**
   - `"Bluewave Courier Services — monthly parcel pickup client"` vs `"ब्लूवेव कूरियर सर्विसेज — मासिक पार्सल पिकअप ग्राहक"` scored cosine similarity `0.7032` and triggered `entity_difference`, landing in **Unique Records**. Because default local embeddings struggle with phonetic brand transliteration across Latin and Devanagari scripts (unlike translated standard vocabulary in Scenario D where English/Hindi/Marathi records `#1`–`#3` hit `0.8765`–`0.9461`), users needing cross-script customer name matching must know to enable **Google Translate** in **Advanced Settings**.
4. **First-Column-Only Ambiguity `(9, 10)` in Scenario A:**
   - `"Horizon Healthcare Clinic..."` vs `"Horizon Healthcare Diagnostics..."` grouped at `0.9289` because matching analyzes column 1 only (`Customer_Summary`), while `Contact_Name` (`Dr. Rao` vs `M. Deshmukh`), `Phone`, `Email`, and `Notes` differ. The UI displays `Differing columns: Contact_Name, Email, Phone, Notes` prominently and leaves the group unresolved/retained, which protects data—though users must inspect secondary columns carefully before clicking `Keep this record`.
5. **Strong Protection on Invoices, Negations, Dates & Amounts (Scenarios B & C):**
   - Date conflict: `2026-03-15` vs `2026-06-15` (`Cosine 0.9868`, caught at `Hybrid 0.6368`, displayed as `"Different dates (2026-03-15 vs 2026-06-15)"`).
   - Invoice ID conflict: `INV-2041` vs `INV-2098` (`Cosine 0.975`, caught at `Hybrid 0.425`).
   - Amount / Quantity conflicts: `450` vs `1850` (`0.827` -> `0.527`), `500` vs `2500` (`0.9825` -> `0.6825`), `120` vs `240` (`0.9702` -> `0.6702`).
   - Negation & status conflicts: `was approved` vs `was not approved` (`0.8998` -> `0.5498`), `completed` vs `pending` (`0.893` -> `0.543`).
6. **Multilingual Nuances (Scenario D):**
   - Semantic cross-language grouping worked very well on standard translated business prose (`#1`–`#3` English/Hindi/Marathi electricity bills: `0.8765`–`0.9461`; `#4`–`#5` English/Hindi server maintenance: `0.8999`).
   - Marathi entity difference (`मुंबई` vs `नागपूर`, `#10`–`#11`) was caught accurately in **Critical Differences** (`Cosine 0.7995` -> `Hybrid 0.4995`, `entity_difference: loc:mumbai != loc:nagpur`).
   - **Missed conflict signal (no data loss):** Hindi `"ग्राहक को यात्रा भत्ता भुगतान स्वीकृत किया गया"` (`approved`) vs `"अस्वीकृत किया गया"` (`rejected`) scored cosine similarity `0.6878` and landed safely in **Potential Matches** (`Borderline semantic similarity with zero critical conflicts`), because `स्वीकृत` / `अस्वीकृत` is not currently paired in the negation/antonym check.
   - **Devanagari numerals below threshold:** Marathi `५००` vs `२५००` (`#8`–`#9`) actually triggered `numeric_difference` in hybrid diagnostics (`cos=0.7407`, `hyb=0.4407`), and because raw cosine similarity (`0.7407`) was just under `0.75`, both records stayed cleanly in **Unique Records**.

---

## 6. Actual User Journey Observations (Steps 1–20)

Browser walkthrough evidence was collected across Scenarios A–D (`qa_test_data/uat/screenshots/uat_upload_initial.png`, `uat_scenario_*_overview.png`, `uat_scenario_*_confirmed_decided.png`, `uat_scenario_*_critical_decided.png`, `uat_scenario_*_downloads.png`).

| Journey Stage | Observed Behavior in Real Browser | Clarity / Potential User Friction |
|---|---|---|
| **1–2. Open App & Understand Upload** | Clean header (`DupDetector AI`, `Help`, `Advanced Options`), clear title `"Find duplicates in your data"` and subtext `"Upload. Compare. Review. Download."`, explicit `CSV` / `PDF` / `Text` switcher, `CSV · Maximum 10 MB` hint, `"Your original data stays unchanged."` | Immediately clear. Expandable `CSV matching info` and `Advanced Settings` stay out of the way by default. |
| **3–5. Select CSV, Upload & Inspect Preview** | After uploading, shows filename, size, ready record count (e.g., `13 record(s) ready · 7 col(s)`), `Valid UTF-8 CSV`, and an expandable preview showing numbered first-column records (`#1`, `#2`, ...). | Very good. Previewing `#12` (blank first cell) explains cleanly why Scenario A reports `14 Total Original Records: 13 with text to compare · 1 blank first cell`. |
| **6. Start Detection** | Primary blue button **`Find Duplicates`** runs analysis smoothly and transitions directly to **`Your analysis results`**. | Clear single CTA. Top action bar offers **`New Analysis`** and **`Download Reports`**. |
| **7. Understand Overview & Progress** | Six single-row cards at `1440px` (`Total Original Records`, `Confirmed Duplicate Groups`, `Unique Records`, `Potential Matches`, `Critical Differences`, `Pending Decisions`), review progress bar (`Completed / Pending`), and green **`Data Safety Status: Reconciled & ready to download`**. | Noticeable visual polish (`T-23` fixed 6-tile wrapping). Helpful reassurance that unreviewed items stay in the cleaned dataset by default. |
| **8–11. Confirmed Duplicates & Decision Making** | Lists groups with plain-English reason (`"Why these records were matched"`), **`Differing columns`** badges, side-by-side cards with yellow **`Differs`** chips, **`Keep this record (#1)`** quick buttons, and explicit choices (`Undecided`, `Keep one record`, `Keep multiple records`, `Keep all records`, `These are not duplicates`). | Very intuitive. Clicking `Keep this record (#1)` immediately updates Record #1 with a green **`Selected to retain`** badge and Record #2 with **`Excluded`**, updating top progress bars live. |
| **12–13. Unique Records & Potential Matches** | **Unique Records** lists ungrouped rows intact. **Potential Matches** shows side-by-side cards with **`Leave for later`**, **`Confirm as duplicates`**, **`Reject the match`**. | Clear safety language (`"Unresolved and rejected pairs keep both records retained safely"`). Slightly inconsistent label style: Confirmed uses **`Undecided`**, Potential uses **`Leave for later`**, Critical uses **`Not decided yet`**. |
| **14. Critical Differences Review** | Highlights red warning box (`"Important difference detected between similar records: Different dates (2026-03-15 vs 2026-06-15)"`), side-by-side diffs, and buttons (`Not decided yet`, **`Keep both records separately`**, `Treat as duplicates — keep Record #A`, `Treat as duplicates — keep Record #B`). | **Confusion point observed:** Heading shows penalized score such as **`60% text similarity`** (Scenario A #3 vs #4) or **`64% text similarity`** (Scenario C #5 vs #6) even when the two sentences are `90%`–`99%` identical by wording (`Cosine Similarity 0.90` / `0.99` is tucked inside collapsed **`Technical conflict details`**). An employee reading two almost-identical lines called `"64% text similarity"` may be confused. |
| **15–20. Progress, Downloads & Output Check** | Top-level **`Downloads (8)`** tab displays verified reconciliation banner (`Original = Retained + Excluded`), visually prominent **`Final Dataset`** card (`Primary Output`, `dupdetector_cleaned_dataset.csv`), **`Excluded Records`** card explicitly noting excluded records are never permanently deleted, and compact **Review Reports** + **Audit & Summary** sections with inline CSV previews. | Very strong hierarchy (`T-21C` improvements are obvious in screenshots). Business users can immediately grab `dupdetector_cleaned_dataset.csv` and still verify what was removed in `dupdetector_excluded_records.csv`. |

---

## 7. Usability Ratings (1–5 Scale)

| UI Area | Rating | Concrete Evidence Supporting Rating |
|---|---|---|
| **Upload Screen** | **4.5 / 5** | Clear `"Find duplicates in your data"` header, obvious `CSV`/`PDF`/`Text` selector, `Maximum 10 MB` limit, validation badge (`Valid UTF-8 CSV`), instant preview, and clear safety statement (`"Your original data stays unchanged."`). Minor deduction because `"first column"` matching scope is inside collapsed `CSV matching info` rather than always visible for multi-column CRM files. |
| **Results Overview** | **4.0 / 5** | Crisp 6-tile KPI row at `1440px`, clear separation between group count vs record count, pending count vs data-safety reconciliation, and non-English local matching banner when multilingual text is detected. Slight cognitive load when scanning both the 6 metric cards and the 2-column progress/safety box before reaching the tabs. |
| **Review Screens** | **4.0 / 5** | Side-by-side record cards with `Differs` field pills, `Selected to retain` / `Excluded` / `Kept separately` status badges, inline explanations, and reversible decisions work very well. Deducted 1 point for: (a) Critical Differences surfacing the penalized hybrid score as `"X% text similarity"`, (b) legal suffix false alerts (`Pvt Ltd`), and (c) slightly varied phrasing for "skip/defer" across tabs (`Undecided` / `Leave for later` / `Not decided yet`). |
| **Downloads** | **4.8 / 5** | `Final Dataset` (`dupdetector_cleaned_dataset.csv`) is unmistakably highlighted with a `Primary Output` badge, plain-English description, row count check (`13 of 14 original row(s) included`), inline preview, and explicit `Excluded Records` reassurance (`"Excluded records are not permanently deleted"`). Remaining 6 audit/investigation reports are cleanly organized without jargon. |

---

## 8. Data Integrity Verification

All downloaded outputs were parsed via Python's `csv` module (`utf-8-sig`) and reconciled against input CSVs and saved browser decisions in `qa_test_data/uat/analyze_uat_results.py` (`qa_test_data/uat/uat_scored_summary.json`):

| Scenario | Original Records | Explicit Decisions Saved in Browser | Retained (`dupdetector_cleaned_dataset.csv`) | Excluded (`dupdetector_excluded_records.csv`) | Equation (`Original = Retained + Excluded`) | Audit Rows (`review_decision_audit.csv`) | Original Columns & Values Intact |
|---|---|---|---|---|---|---|---|
| **A — Customer DB** | 14 | Group #1 -> Keep #1 (excludes #2); Critical #1 -> Keep Both (#3, #4 retained) | **13** | **1** (`#2`) | `14 = 13 + 1` — **PASS** | 14 (13 `RETAINED`, 1 `EXCLUDED`) | **PASS** (7/7 cols) |
| **B — Product Catalogue** | 14 | Group #1 -> Keep #1 (excludes #2); Critical #1 -> Keep Both (#7, #8 retained) | **13** | **1** (`#2`) | `14 = 13 + 1` — **PASS** | 14 (13 `RETAINED`, 1 `EXCLUDED`) | **PASS** (6/6 cols) |
| **C — Invoices & Txns** | 14 | Group #1 -> Keep #1 (excludes #2); Critical #1 -> Keep Both (#5, #6 retained) | **13** | **1** (`#2`) | `14 = 13 + 1` — **PASS** | 14 (13 `RETAINED`, 1 `EXCLUDED`) | **PASS** (6/6 cols) |
| **D — Multilingual** | 12 | Group #1 (#1,#2,#3) -> Keep #1 (excludes #2, #3); Critical #1 -> Keep Both (#10, #11 retained) | **10** | **2** (`#2`, `#3`) | `12 = 10 + 2` — **PASS** | 12 (10 `RETAINED`, 2 `EXCLUDED`) | **PASS** (4/4 cols, UTF-8 Devanagari intact) |

**Verified Guarantees:**
- Unresolved duplicate groups, unresolved critical differences, unresolved potential matches, unique records, and blank-first-cell rows (`Scenario A #12`) all remained safely retained in `dupdetector_cleaned_dataset.csv`.
- No original columns, Unicode characters (Hindi/Marathi Devanagari), or values were truncated or altered.
- `dupdetector_analysis_summary.csv` reported `Reconciliation Status: Verified (Original = Retained + Excluded)` across every scenario.

---

## 9. Download Acceptance

All **32 CSV downloads** (8 files × 4 scenarios) were triggered via the real Chrome UI download buttons and saved in `qa_test_data/uat/downloads/scenario_{a,b,c,d}/`:

| Export File | Verified Across Scenarios A–D | Exact Row Counts (A / B / C / D) | Acceptance Assessment |
|---|---|---|---|
| `dupdetector_cleaned_dataset.csv` | Present, valid UTF-8 CSV, exact original columns & row order | `13 / 13 / 13 / 10` | **ACCEPTED** — Clean drop-in business dataset with safe defaults. |
| `dupdetector_excluded_records.csv` | Present, contains excluded rows + original record # + exclusion reason + retained reference | `1 / 1 / 1 / 2` | **ACCEPTED** — Clear safety net; zero permanent data loss. |
| `dupdetector_confirmed_duplicate_groups.csv` | Present, lists group ID, similarity scores, decision, kept & excluded record numbers | `2 / 2 / 1 / 2` | **ACCEPTED** — Matches review tab state. |
| `dupdetector_unique_records.csv` | Present, preserves ungrouped rows intact with original columns | `4 / 2 / 2 / 3` | **ACCEPTED** — Accurate accounting. |
| `dupdetector_potential_matches.csv` | Present, includes borderline candidate pairs and decisions (0 header-only rows when empty) | `0 / 1 / 0 / 1` | **ACCEPTED** — Clean empty-state structure when 0 pairs. |
| `dupdetector_critical_differences.csv` | Present, records similarity, conflict signals/reasons, and user decision | `3 / 3 / 5 / 1` | **ACCEPTED** — Clear audit evidence of alerts & choices. |
| `dupdetector_review_decision_audit.csv` | Present, one row per original record with `RETAINED`/`EXCLUDED`, category, status, reason | `14 / 14 / 14 / 12` | **ACCEPTED** — Complete per-record traceability. |
| `dupdetector_analysis_summary.csv` | Present, 17 metric rows matching UI KPI cards and reconciliation verdict | `17 / 17 / 17 / 17` | **ACCEPTED** — Accurate executive summary. |

---

## 10. Human UAT Checklist (For Project Owner Execution)

> **Important Honesty Statement:** No external human employee participated during this session. Therefore, **zero human participant results are recorded or fabricated below**. Use this uncoached checklist with a non-technical colleague and record raw observations before coaching them.

### Facilitator Rules
1. Provide `qa_test_data/uat/datasets/scenario_a_customer_database.csv` and `scenario_c_invoice_transactions.csv` (or a sanitized sample spreadsheet).
2. Open `http://localhost:8501` (`.\venv\Scripts\python.exe -m streamlit run app.py`).
3. Do **not** explain AI, cosine similarity, hybrid scores, or button meanings during Tasks 1–6. Note every hesitation, question, or misclick.

### Task Checklist & Recording Sheet

| Step | Uncoached User Task | Success Criteria | Outcome (`Independent` / `Needed Help` / `Failed`) | Questions, Confusing Terms, or Errors Observed |
|---|---|---|---|---|
| **1** | Upload `scenario_a_customer_database.csv` and verify it loaded properly. | User picks CSV, uploads file, checks preview/row count without help. | *[Pending live participant]* | |
| **2** | Start duplicate detection. | User locates and clicks **Find Duplicates**. | *[Pending live participant]* | |
| **3** | Explain what the numbers on the overview cards mean. | User correctly distinguishes Duplicate Groups vs Critical Differences vs Pending Decisions without help. | *[Pending live participant]* | |
| **4** | Open **Confirmed Duplicates** and explain why Group #1 matched, then choose one record to keep. | User reads `Why these records were matched` / `Differing columns`, picks one record (`Keep this record`), and sees Retained/Excluded badges. | *[Pending live participant]* | |
| **5** | Open **Critical Differences** and handle `Northstar Logistics` / `CUST-401 vs CUST-889` / `Invoice dates`. | User understands conflict warning and keeps distinct records separate instead of blindly deleting one. | *[Pending live participant]* | |
| **6** | Download the final cleaned spreadsheet. | User navigates to **Downloads (8)** and downloads `dupdetector_cleaned_dataset.csv` first (not a sub-report). | *[Pending live participant]* | |
| **7** | Ask: *"What happened to the records you excluded, and what happened to items you left undecided?"* | User accurately states excluded rows are saved in `dupdetector_excluded_records.csv` (not deleted) and undecided items remain in the cleaned dataset. | *[Pending live participant]* | |

### Participant Debrief Questions
- Which labels or numbers made no sense without technical explanation?
- Did `"60% text similarity"` / `"64% text similarity"` on Critical Differences confuse you?
- Was it obvious that only the **first CSV column** is used for duplicate detection?
- Would you trust this output before importing it back into your CRM/ERP? Why or why not?

---

## 11. Defects and Usability Issues Identified

| ID | Category | Severity | Observation & Evidence | Business Impact |
|---|---|---|---|---|
| **UAT-01** | UX / Score Clarity | **Medium** | On Critical Differences cards (e.g., Scenario A #3 vs #4, Scenario C #5 vs #6), the header displays the penalized hybrid score as **`60% text similarity`** / **`64% text similarity`** (`Hybrid Score 0.60` / `0.64`) even when the actual wording similarity is `90%` / `99%` (`Cosine Similarity 0.90` / `0.99`). | Ordinary users see two almost-identical sentences labeled `"60% text similarity"`, which erodes trust in the score label. |
| **UAT-02** | Detection / Entity Normalization | **Medium** | Scenario A `#3` vs `#4` (`Northstar Logistics Pvt Ltd...` vs `Northstar Logistics...`, `Cosine 0.8999`) was demoted to Critical Differences because `entity_difference` compared `org:northstar logistics pvt ltd` vs `org:northstar logistics` without normalizing common corporate suffixes (`Pvt Ltd`, `Ltd`, `Inc`, `LLP`). | Generates avoidable Critical Difference noise on genuine CRM duplicates that only drop `"Pvt Ltd"`. |
| **UAT-03** | Detection / Cross-Script Transliteration | **Medium** | Scenario A `#13` vs `#14` (English `"Bluewave Courier Services..."` vs Hindi transliteration `"ब्लूवेव कूरियर सर्विसेज..."`) scored `0.7032` (`entity_difference`) and landed in **Unique Records** in local default mode. | Bilingual databases containing transliterated proper names in Latin + Devanagari miss cross-script duplicate detection unless Google Translate is manually enabled. |
| **UAT-04** | UX / First-Column Matching Awareness | **Low–Medium** | Because CSV matching compares column 1 only (`CSV matching info` is collapsed by default), pairs like Scenario A `#9` vs `#10` (`Horizon Healthcare Clinic` vs `Diagnostics`) group at `0.9289` even when `Contact_Name`, `Email`, and `Phone` differ. Side-by-side `Differing columns` mitigates risk, yet users unfamiliar with CSV column behavior might expect multi-column matching. | Risk of overlooking differing contact details if a user clicks `Keep this record` hastily. |
| **UAT-05** | Detection / Hindi Antonym Coverage | **Low** | Scenario D `#6` vs `#7` (`स्वीकृत` = approved vs `अस्वीकृत` = rejected) scored `0.6878` and landed safely in **Potential Matches**, rather than being flagged specifically as a polarity conflict (`negation_polarity_difference`). | Safe by default (both retained), but a clearer conflict alert would help reviewers spot Hindi approval/rejection pairs faster. |
| **UAT-06** | UX / Label Consistency | **Low** | Deferral option uses different labels across tabs: **`Undecided (keep all for now)`** (Confirmed), **`Leave for later`** (Potential), and **`Not decided yet (keep both for now)`** (Critical). | Minor cognitive friction for first-time users moving across tabs. |

---

## 12. Unsupported Functionality (Confirmed Scope Boundaries)

- **Multi-column weighted matching for CSVs:** Matching inspects the first column only; secondary columns (`SKU`, `Phone`, `Email`, `Amount_USD`) are preserved and highlighted as differing columns, not scored directly.
- **OCR / Scanned PDF extraction & PDF rebuilding:** Only selectable text from searchable PDFs is extracted; scanned PDFs and corrected PDF exports are not supported.
- **Automatic record merging / field survivorship:** Users retain or exclude whole original rows; field-level merging across two rows is not supported.
- **Offline cross-script proper-noun transliteration matching:** Requires opt-in Google Translate in Advanced Settings for transliterated entity names across scripts.
- **Excel (`.xlsx`) / live CRM connectors:** CSV, searchable PDF, and pasted plain text only.

---

## 13. Recommended Priorities

1. **Priority 1 (High — Human Validation & Score Label Fix):**
   - Conduct the **Section 10 Human UAT Checklist** with 2–3 real non-technical business users and log results before full rollout.
   - Fix **UAT-01**: display raw text wording similarity alongside (or distinct from) conflict adjustment on Critical Differences cards (e.g., `"99% wording similarity · downgraded due to date conflict"`) instead of calling the penalized score `"64% text similarity"`.
2. **Priority 2 (Medium — CRM Practicality):**
   - Address **UAT-02** by normalizing common legal/corporate entity suffixes (`Pvt Ltd`, `Ltd`, `Inc`, `LLC`, `LLP`) inside entity comparison so missing `"Pvt Ltd"` does not trigger a blocking organization-mismatch alert.
   - Address **UAT-04** by elevating a concise 1-line `"Matches using the 1st column"` badge right under CSV upload/preview.
3. **Priority 3 (Low — Multilingual & Copy Polish):**
   - Address **UAT-05** (add common Hindi polarity pairs like `स्वीकृत` / `अस्वीकृत` to antonym checks) and **UAT-06** (standardize `"Not decided yet (keep retained)"` across all 3 review tabs).
   - Clarify in `CSV matching info` / `Advanced Settings` when enabling Google Translate helps for cross-script transliterated brand names (**UAT-03**).

---

## 14. Overall Acceptance Verdict

**Verdict: `INCOMPLETE`** *(Human UAT Participant Validation Outstanding; Automated Browser/Functional UAT Meets `ACCEPTED WITH CONDITIONS`)*

**Justification:**
- **Why `INCOMPLETE` formally:** Section 8 & Section 9 explicitly require real human participant validation (`INCOMPLETE` applies when human or technical validation is still outstanding). Because no live non-technical human employee participated during this test window, signing off as fully `ACCEPTED` would violate strict QA honesty rules.
- **Why the underlying build is provisionally `ACCEPTED WITH CONDITIONS`:** Across 4 realistic business datasets, 54 records, real headless Chrome journeys, and 32 verified CSV downloads:
  - **Data Trust & Reconciliation:** `100%` pass (`Original = Retained + Excluded`, `0` lost columns, `0` silent exclusions, `32/32` downloads verified).
  - **Safety Against False Deletions:** `1.000` precision (`0` false-positive groupings of differing invoices, amounts, dates, SKUs, negations, or cities).
  - **Conditions Before Unconditional Business Release:** Complete Section 10 with a real human user, fix the misleading `"X% text similarity"` display label on Critical Differences (**UAT-01**), and improve legal-suffix entity normalization (**UAT-02**) plus first-column visibility (**UAT-04**).
