# DupDetector AI — Frontend Specification

**Status:** Historical initial frontend specification. *Current UI note:* The application now uses a **warm light theme** (`#F8F7F4` background, `#1D4ED8` primary accent in `.streamlit/config.toml`) with a top-navigation upload workspace (`CSV` / `PDF` / `Text`), interactive review tabs, reconciliation panel, and `Downloads (8)` hub. Dark-theme references below describe the superseded pre-redesign prototype.

## 1. Purpose

Define the behavior and visual expectations of the existing Streamlit dashboard. The objective is to improve usability and reliability without replacing the established interface or inventing new screens.

## 2. Current documented interface

The original prototype was a custom dark-themed Streamlit dashboard branded **DUPDETECTOR AI**. *(Superseded: the active application uses a light theme configured in `.streamlit/config.toml`.)*

The documented sidebar includes:
1. Ingestion Channel.
2. Manual Feed.
3. CSV Spreadsheet.
4. PDF Document.
5. Manual Text Canvas.
6. Model Parameters.
7. Similarity Cutoff Threshold.
8. Execute AI Analysis button.

The documented main dashboard includes:
- Pipeline System Architecture.
- Platform Core Capabilities.
- Multilingual Support & Translation.
- Contextual Neural Embeddings.
- Topology Cluster Visualizer.
- Diagnostic Match Metrics.

The UI describes the pipeline as Input → Translate → Vectorize → Analytics.

Verify all labels and sections against the current app before modifying them.

## 3. Visual design rules

### Preserve first
- Retain the established light theme (`.streamlit/config.toml`) and DupDetector AI identity (the initial baseline used a dark theme prior to the UI redesign).
- Do not redesign the dashboard from scratch.
- Do not replace the current visual language with a generic template.
- Inspect existing CSS, Streamlit theme configuration, screenshots, and component styles before changing values.

### Colors
The exact color tokens are not established in this document. Extract the current values from source code and record them here before making a visual change.

| Token | Current value |
|---|---|
| Page background | Inspect existing implementation |
| Sidebar background | Inspect existing implementation |
| Card/surface background | Inspect existing implementation |
| Primary/accent color | Inspect existing implementation |
| Success color | Inspect existing implementation |
| Warning color | Inspect existing implementation |
| Error color | Inspect existing implementation |
| Primary text | Inspect existing implementation |
| Secondary text | Inspect existing implementation |
| Border/divider | Inspect existing implementation |

Do not invent hex values and silently replace the existing palette.

### Typography
Inspect current font declarations and Streamlit theme settings. Preserve the current typography unless a specific readability issue is identified. Use consistent heading, body, caption, and metric hierarchy.

### Layout and components
- Keep the ingestion controls easy to find.
- Make the analysis action visually clear.
- Use consistent spacing, card padding, alignment, and section hierarchy.
- Ensure labels and controls remain readable at common desktop widths.
- Avoid unnecessary animation and visual clutter.
- Provide clear empty, loading, success, and error states.

## 4. Input interaction requirements

### Manual input
- Explain that each line represents a record if that matches the actual parser.
- Handle blank input and blank lines clearly.
- Do not silently discard records without a documented rule.
- Preserve Unicode text.

### CSV upload
- State accepted file format and expected column structure based on the actual parser.
- Explain missing-column or malformed-file errors.
- Show a preview or record count only if supported by the current implementation or approved as a ticket.

### PDF upload
- State that text extraction depends on extractable PDF text.
- Explain when a scanned/image-only PDF cannot be processed by the current extraction path.
- Show a useful message when no text is extracted.

## 5. Analysis interaction states

The interface should clearly communicate:
- Ready for input.
- Input validation failure.
- Analysis in progress.
- Analysis completed.
- No candidate matches found.
- Translation/model/file-processing failure.

Do not show success before processing actually completes. Prevent accidental duplicate submissions if the current Streamlit workflow supports a safe mechanism.

## 6. Results presentation

Where these outputs exist in the current application, present:
- Candidate matched pairs.
- Similarity score.
- Configured threshold.
- Cluster membership.
- Similarity matrix/heatmap.
- Network graph.
- Diagnostic information.

Rules:
- Use “potential match” or “candidate duplicate,” not “confirmed duplicate.”
- Make record identifiers/labels traceable to the input.
- Format scores consistently and do not imply unsupported precision.
- Keep graph and matrix labels readable.
- Explain isolated nodes and no-match states.
- Ensure displayed values come from the actual analysis result, not hardcoded sample data.

## 7. Frontend-to-processing integration

The documented application uses Streamlit to collect input and execute Python processing logic. No separate REST API is confirmed.

Therefore:
- Do not invent API endpoints or add a frontend API client.
- Trace the current Streamlit-to-processing function calls before changing integration.
- Keep UI code separate from processing logic where the existing structure permits.
- Avoid expensive model loading on every rerun; verify current caching first.
- Use session state only for appropriate temporary UI/session state.
- Do not store secrets or large sensitive datasets in session state unnecessarily.

## 8. Accessibility and responsive behavior

- Use descriptive labels for controls.
- Do not rely on color alone to communicate match status.
- Maintain sufficient text/background contrast.
- Ensure keyboard-accessible controls where supported by Streamlit.
- Avoid tiny text in graph legends and tables.
- Check layout at typical laptop/desktop widths.

## 9. Frontend change acceptance criteria

- Existing brand and current light theme (`.streamlit/config.toml`) are preserved.
- All current input methods remain functional.
- Labels accurately describe accepted inputs.
- Loading, empty, success, and error states are understandable.
- Results match underlying processing output.
- No user text is rendered as unsafe HTML.
- No API integration is invented.
- Application launches and existing UI workflows pass regression testing.

## 10. UI change workflow

Before editing:
1. Inspect current screenshots and source styles.
2. Identify the exact usability problem.
3. List the affected UI sections/files.
4. Propose a minimal change.
5. Implement only the approved change.
6. Compare before/after screenshots.
7. Test the relevant input and result workflows.
