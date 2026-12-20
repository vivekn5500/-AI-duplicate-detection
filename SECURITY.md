# Security Policy — DupDetector AI

## Supported Version

Security fixes target the active repository codebase (`app.py` and core modules) on the current release branch. This project is an academic/portfolio application and does not provide formal SLA guarantees.

## Threat Model & Implemented Controls

DupDetector AI treats all uploaded files, filenames, extracted text, and external translation responses as untrusted input:

- **Upload validation & DoS bounds (`upload_utils.py`, `.streamlit/config.toml`):** Enforces a `10 MB` upload cap (checked before reading payload bytes), `100`-page PDF cap, `1,000`-record analysis cap, UTF-8 CSV checks (rejecting NUL bytes and binary/invalid encodings), and `%PDF-` header checks (blocking encrypted, empty, scanned/image-only, and corrupt PDFs).
- **HTML / XSS protection (`html_utils.py`, `app.py`):** Escapes user records, keywords, reasons, graph tooltips, and uploaded filenames (`escape_html`) before HTML rendering. PyVis graph HTML is generated in memory with `cdn_resources="in_line"`.
- **CSV formula-injection protection (`upload_utils.py`, `export_utils.py`):** By default (`sanitize_formulas=True`), exported CSV string cells beginning with formula indicators (`=`, `+`, `-`, `@`, tab, or CR, including after leading whitespace/control chars) are prefixed with a leading apostrophe (`'`) on export without mutating in-memory records.
- **In-memory data handling & privacy:** Uploaded CSV/PDF payloads are parsed in memory (`io.StringIO` / `fitz.open(stream=...)`) and stored only in per-session `st.session_state`. Application code does not write uploaded records to disk or a database.
- **Opt-in external translation (`translation_utils.py`):** External Google Translate calls are **disabled by default** (`allow_external_translation=False`). When enabled explicitly by the user in **Advanced Settings**, non-English/ambiguous strings are sent externally with per-request timeouts (`10s`), a batch budget (`45s`), and a 3-failure circuit breaker.
- **No hardcoded secrets:** No API keys, tokens, `.env` files, or `st.secrets` credentials are required for local operation.
- **In-memory iframe rendering:** `app.py` renders the PyVis similarity graph inline via `st.iframe` (`srcdoc`) with HTML-escaped node tooltips.

## Reporting a Vulnerability

Do **not** open a public issue with exploit details, real personal data, or credentials.

To report a security issue responsibly, contact the repository maintainer (**Vivek Neharkar**, GitHub [@vivekn5500](https://github.com/vivekn5500)) privately using GitHub Security Advisories (if enabled on the repository) or a private message. Please include:

1. Affected file/feature and reproduction steps using synthetic data only.
2. Expected vs actual behavior and potential impact.
3. Suggested fix (optional).

## Safe Deployment Notes

- Do **not** commit `.env`, `.streamlit/secrets.toml`, local logs, browser profiles, or real user datasets.
- Keep `allow_external_translation=False` as the default in public deployments and display a clear notice if users can opt in to third-party translation.
- Size public instances with `>=2 GB` RAM for PyTorch + `paraphrase-multilingual-MiniLM-L12-v2` cold starts.
