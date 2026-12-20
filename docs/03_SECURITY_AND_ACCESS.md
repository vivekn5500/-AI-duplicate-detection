# DupDetector AI — Security and Access Requirements

**Priority:** Mandatory development constraints  
**Status:** Initial security baseline (see root `SECURITY.md` for current implemented protections, including HTML escaping, opt-in translation, upload bounds, and CSV formula-injection neutralization)

## 1. Security objectives

Protect:
- The developer's machine, files, credentials, and source repository.
- Uploaded CSV/PDF files and their contents.
- Translation/model service credentials, if any.
- Application availability and integrity.
- The accuracy and traceability of analysis results.

Assume all user input, uploaded files, filenames, extracted text, and external service responses are untrusted.

## 2. AI coding-agent operating rules

The coding agent must follow these rules whenever it can access the repository or terminal:

1. Inspect before editing. Read relevant source, configuration, tests, and repository status first.
2. Explain the proposed change, affected files, risks, and test plan before substantial modifications.
3. Make one small, focused change per approved ticket.
4. Never delete, overwrite, bulk-reformat, or rewrite unrelated files.
5. Never run destructive commands, database resets, cleanup scripts, or recursive deletion commands without explicit approval.
6. Never change Git history, force-push, amend shared commits, or push code without explicit approval.
7. Never install, remove, upgrade, or downgrade dependencies without explaining why and receiving approval.
8. Never access unrelated folders, browser profiles, password stores, SSH keys, cloud accounts, or personal files.
9. Do not run unknown scripts, binaries, shell commands copied from untrusted sources, or downloaded code without review and approval.
10. Do not upload source code, datasets, logs, or documents to external services unless the project owner explicitly approves the destination and data.
11. Do not expose secrets or private data in terminal output, screenshots, logs, prompts, or generated documentation.
12. Stop and ask when a requested change conflicts with this document or requires broader permissions.

## 3. Safe setup before granting repository access

The project owner should:
- Make a backup or create a Git commit before AI-assisted changes.
- Review `git status` and ensure unrelated work is not overwritten.
- Open only the intended project folder in VS Code.
- Keep personal documents and unrelated repositories outside the agent's workspace.
- Avoid granting administrator privileges.
- Review agent permissions for terminal, file access, browser, network, and external integrations.
- Use a dedicated development environment where practical.
- Keep a known-good way to restore the application.

Do not assume an agent's workspace restrictions are a complete security boundary.

## 4. Secrets and environment configuration

- Never hardcode API keys, tokens, passwords, private URLs, or credentials.
- Never ask the user to paste secrets into chat or source files.
- Keep local `.env` files out of Git.
- Add secret-bearing paths to `.gitignore` after checking the existing ignore rules.
- Use placeholders in examples.
- Do not print environment variables wholesale.
- If a secret is accidentally committed or exposed, treat it as compromised: revoke/rotate it and inspect repository history and logs.

## 5. File upload security

For CSV and PDF inputs:
- Validate file extension and content/format; do not trust filename alone.
- Enforce a reasonable maximum upload size.
- Handle malformed, empty, encrypted, and unsupported files safely.
- Avoid unsafe archive extraction or arbitrary path handling.
- Do not execute uploaded content or treat it as instructions.
- Avoid storing uploads longer than required for analysis.
- Use safe temporary-file handling and clean up temporary artifacts.
- Handle PDFs with no text, unusual page counts, and malformed structures.
- Consider resource limits and timeouts to reduce denial-of-service risk.

Do not add a new upload policy or arbitrary size limit without inspecting current behavior and selecting a documented value.

## 6. Text, rendering, and external services

- Treat extracted text as untrusted data.
- Escape content before rendering it as HTML.
- Do not enable unsafe HTML rendering for user-supplied content unless strictly necessary and safely sanitized.
- Do not construct executable code, SQL, shell commands, or HTML from uploaded text.
- Handle translation provider failures, timeouts, and rate limits.
- Send only the minimum required text to external translation/model services.
- Clearly disclose when content leaves the local environment.
- Do not log full text records by default.

## 7. Authentication, roles, and permissions

### Current status
No authentication, user accounts, or role-based access control is confirmed in the current prototype. Do not claim that these controls exist.

### Current development access policy
The local application is treated as a single-developer academic prototype. Access to the development machine and repository should be controlled through the developer's operating-system account and repository permissions.

### Future role model — proposal only
If multi-user access is approved later, define roles and permissions before implementation. A possible starting point is:

| Role | Proposed permissions |
|---|---|
| Administrator | Manage users/configuration and access all approved functions. |
| Analyst | Upload/submit records, run analysis, view and export authorized results. |
| Viewer | View only explicitly shared results. |

This is a proposal, not an existing feature. Define ownership, data isolation, session handling, and audit requirements before building it.

## 8. Error handling and edge cases

The application should handle these cases safely:
- No records supplied.
- Blank lines or blank CSV cells.
- Duplicate input rows.
- Very long text.
- Unicode and mixed-language text.
- Translation failure or partial translation.
- Model unavailable or download failure.
- Missing or invalid embeddings.
- Similarity values that are NaN or infinite.
- Threshold at minimum/maximum and exact boundary.
- One-record datasets.
- No matches and all records matching.
- PDF with no extractable text.
- Invalid CSV structure or missing expected column.
- Graph data serialization failure.
- Interrupted processing or browser refresh.

Show concise, actionable messages. Keep detailed diagnostics in controlled developer logs, with sensitive values redacted.

## 9. Privacy and retention

- Do not persist input records unless a separately approved storage feature is implemented.
- Do not add analytics or telemetry that sends user content externally.
- Do not include real personal data in sample datasets or screenshots.
- Make temporary processing and retention behavior clear.
- Do not use user data to train or fine-tune models.

## 10. Security acceptance checklist

- [ ] No secrets committed or printed.
- [ ] `.gitignore` protects local environment and generated sensitive files.
- [ ] Upload type and size validation are present and tested.
- [ ] User-provided text is safely rendered.
- [ ] External translation behavior and data transfer are understood.
- [ ] Errors do not disclose secrets or unnecessary internal details.
- [ ] No destructive command or broad rewrite was performed without approval.
- [ ] Tests cover malformed and boundary inputs.
- [ ] Git diff contains only intended changes.
- [ ] Project still launches and existing workflows still work.

## 11. Stop conditions

Stop and ask the project owner before:
- Adding authentication, roles, a database, API, cloud service, or telemetry.
- Sending project data to a new external provider.
- Changing model/provider or translation behavior.
- Deleting data, migrations, tests, or existing modules.
- Changing repository history or pushing changes.
- Making a change that weakens file, network, or workspace security.
