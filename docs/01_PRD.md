# DupDetector AI — Product Requirements Document (PRD)

**Project:** Multilingual AI-Based Duplicate Detection System  
**Application:** DupDetector AI  
**Document status:** Historical initial baseline (superseded on implemented features by `README.md`, `docs/qa/`, and the checked-out codebase)  
**Project type:** MCA major-project academic prototype

## 1. Product summary

DupDetector AI is a Python-based application intended to identify potentially duplicate or semantically similar text records. Unlike exact-string matching, it compares the semantic representations of text. It also aims to compare records written in different languages through a translation-assisted workflow.

The current implementation uses Streamlit (light theme), Sentence-BERT (`paraphrase-multilingual-MiniLM-L12-v2`), a rule-based hybrid critical-difference engine, opt-in Deep Translator, cosine similarity, human-in-the-loop review with reconciliation, and 8 validated CSV exports. Historical planning statements below reflect the original baseline; verify live behavior in source code and `tests/`.

## 2. Problem statement

Traditional exact-text or keyword matching can miss records that express similar meanings with different wording, sentence structure, or language. Manually reviewing large collections of text is time-consuming.

The application aims to help users surface candidate matches for human review. A similarity score is evidence of semantic resemblance, not proof that two records are duplicates.

## 3. Product goals

1. Accept text records through supported input channels.
2. Process records consistently and safely.
3. Identify candidate semantic matches using embeddings and similarity calculations.
4. Support cross-language comparison through translation into English.
5. Present results in understandable tables and visualizations.
6. Make the matching threshold configurable.
7. Provide a testable, explainable academic prototype suitable for demonstration and evaluation.

## 4. Non-goals for the current baseline

Do not add these unless the project owner explicitly approves a separate scope change:
- Production multi-tenant SaaS functionality.
- User accounts, authentication, or role-based access.
- A persistent database or permanent analysis history.
- A separate REST API or a React frontend.
- Cloud deployment, distributed processing, or enterprise-scale guarantees.
- Native multilingual embeddings. The documented baseline is translation-assisted.
- Automatic deletion or merging of records identified as duplicates.
- Claims of perfect duplicate detection or guaranteed accuracy.

## 5. Target users and use cases

### Primary user
An academic evaluator, student, or operator who supplies a set of text records and reviews candidate duplicate relationships.

### Example use cases
- Paste multiple text records manually and analyze them.
- Upload a CSV containing text records and analyze the rows.
- Upload a PDF and extract text for analysis.
- Compare records that use different wording.
- Compare non-English records after translation into English.
- Adjust the similarity threshold and inspect how candidate matches change.
- Review matched pairs, clusters, a network graph, and a similarity matrix where these are implemented and verified.

## 6. Functional requirements

| ID | Requirement | Verification |
|---|---|---|
| FR-01 | Provide a manual text input workflow. | Submit multiple records and confirm they are parsed as intended. |
| FR-02 | Provide CSV upload and record extraction. | Upload valid, malformed, empty, and unsupported CSV examples. |
| FR-03 | Provide PDF upload and text extraction using the documented PDF library. | Test text-based, empty, and scanned/image-only PDFs. |
| FR-04 | Normalize/prepare text before analysis. | Inspect behavior for whitespace, empty values, Unicode, and punctuation. |
| FR-05 | Translate non-English records to English using the configured translation library. | Test supported languages, translation failures, and network failures. |
| FR-06 | Generate sentence embeddings using the configured model. | Verify output shape and handling of empty or failed inputs. |
| FR-07 | Calculate pairwise cosine similarity. | Compare output shape, range, symmetry, and diagonal values. |
| FR-08 | Apply a user-configurable similarity threshold. | Verify boundary behavior at, below, and above the threshold. |
| FR-09 | Group related records using the actual implemented clustering logic. | Verify cluster membership against known test data. |
| FR-10 | Display matched-pair diagnostics and similarity values where implemented. | Compare displayed results with underlying calculation output. |
| FR-11 | Display a similarity matrix/heatmap where implemented. | Verify labels, values, diagonal, and symmetry. |
| FR-12 | Display an interactive network graph where implemented. | Verify nodes and edges against the actual match relationships. |
| FR-13 | Use YAKE keyword extraction only where its current integration is confirmed. | Trace keyword extraction from function to UI/output. |

## 7. Non-functional requirements

- **Correctness:** Results must reflect the actual similarity and clustering logic.
- **Transparency:** Label matches as potential matches, not confirmed duplicates.
- **Robustness:** Invalid input and external-service failures should produce understandable errors.
- **Privacy:** Do not log or disclose uploaded text unnecessarily.
- **Security:** Treat uploaded files and their contents as untrusted.
- **Performance:** Avoid unnecessary repeated model loading; measure performance before claiming scalability.
- **Maintainability:** Prefer small, focused changes and preserve the existing project structure.
- **Usability:** Explain input requirements, progress, errors, and results clearly.
- **Reproducibility:** Record model/configuration and test conditions where practical.

## 8. Main user workflow

1. User opens the Streamlit application.
2. User selects manual input, CSV, or PDF ingestion.
3. User supplies text or uploads a file.
4. Application validates the input and extracts records.
5. Application prepares text.
6. Non-English records are translated to English, if translation is enabled and required.
7. Sentence-BERT generates embeddings.
8. Cosine similarity is calculated.
9. The configured threshold is applied.
10. The existing clustering logic groups related records.
11. The application presents available diagnostics and visualizations.
12. User reviews candidate matches; the application does not automatically delete or merge records.

## 9. Success metrics and evaluation

Do not invent performance or accuracy figures. Establish a labelled evaluation dataset before reporting model quality.

Recommended measures:
- Precision: proportion of predicted matches that are true matches.
- Recall: proportion of true matches found.
- F1-score: harmonic mean of precision and recall.
- False-positive rate and false-negative examples.
- Processing time by record count.
- Translation failure rate.
- File extraction success rate.
- Application error rate during test runs.

Record the dataset, language, threshold, model version, and test procedure alongside reported metrics. A threshold such as 0.75 is a configurable starting value, not a validated universal optimum.

## 10. Acceptance criteria for the current prototype

- Each input method can be exercised independently.
- Invalid and empty inputs are handled without an unhandled application crash.
- Embeddings are generated for valid prepared records.
- Similarity output has the expected dimensions and valid numeric values.
- The threshold comparison follows one clearly documented boundary rule.
- Displayed matched pairs agree with the underlying match output.
- Cluster and graph behavior agrees with the actual algorithm.
- PDF/CSV extraction errors are visible and understandable.
- No feature is described as implemented unless verified in source code and runtime tests.

## 11. Assumptions and open questions

The following must be checked against the repository:
- Exact CSV column selection and row-to-record mapping.
- How PDF text is segmented into individual records.
- Exact preprocessing steps.
- Translation language detection and error handling.
- Exact threshold comparison (`>` or `>=`).
- Clustering algorithm and its transitive/grouping behavior.
- Whether graph edges represent threshold-qualified pairs.
- Where YAKE results are used.
- Whether result export exists.
- Current test coverage and measured performance.

## 12. Scope-change rule

Before adding a new feature, explain the user problem it solves, affected modules, security/privacy implications, test plan, and maintenance cost. Wait for project-owner approval before expanding scope.
