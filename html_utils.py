"""HTML escaping and safe rendering helpers for DupDetector AI."""

import html


def escape_html(value):
    """Escape untrusted text for safe insertion into HTML content and attributes."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def clean_html_for_markdown(html_str):
    """Strip line indentation and blank lines for Streamlit Markdown HTML blocks."""
    lines = [line.strip() for line in html_str.split("\n")]
    cleaned_lines = [line for line in lines if line]
    return " ".join(cleaned_lines)


def format_score_for_display(score, threshold=None, is_subthreshold=False):
    """Format similarity score, avoiding misleading 2-decimal rounding up to threshold."""
    score_val = float(score)
    formatted_2d = f"{score_val:.2f}"
    if is_subthreshold and threshold is not None:
        thresh_val = float(threshold)
        if score_val < thresh_val and formatted_2d >= f"{thresh_val:.2f}":
            return f"{score_val:.3f}"
    return formatted_2d


def build_cluster_card_html(group_number, items, keywords, item_positions=None):
    """Build a cluster card HTML block with escaped items and keywords."""
    badge_elements = "".join(
        f'<span class="keyword-badge">#{escape_html(kw)}</span>'
        for kw in keywords
    )
    keywords_block = (
        f'<div class="badge-container"><span class="keyword-prefix">Keywords:</span> {badge_elements}</div>'
        if badge_elements
        else ""
    )
    group_item_parts = []
    for idx, item in enumerate(items):
        pos = (
            item_positions[idx]
            if item_positions is not None and idx < len(item_positions)
            else None
        )
        pos_badge = (
            f'<span class="group-record-pos">(Record #{escape_html(pos)})</span>'
            if pos is not None
            else ""
        )
        group_item_parts.append(
            f'<div class="group-item"><span class="group-record-text">• {escape_html(item)}</span>{pos_badge}</div>'
        )
    group_items_html = "".join(group_item_parts)
    return f"""
    <div class="group-card">
        <div class="group-title">
            <span class="group-title-main"><span style="color:#315EAA;">●</span> Group {int(group_number)}</span>
            <span class="group-count-pill">({len(items)} matching items)</span>
        </div>
        {group_items_html}
        {keywords_block}
    </div>
    """


def build_match_card_html(
    match_number,
    badge_style,
    level_text,
    score,
    record_a,
    record_b,
    common_terms,
    pos_a=None,
    pos_b=None,
    semantic_score=None,
    detected_signals=None,
    risk_flags=None,
    human_review_recommended=None,
    card_prefix="Match",
    review_reason_text=None,
    strength_label=None,
    review_status_text=None,
    threshold=None,
    is_subthreshold=False,
    side_by_side=False,
):
    """Build a match diagnostic card HTML block with escaped records."""
    safe_badge = escape_html(badge_style)
    safe_level = escape_html(level_text)
    safe_prefix = escape_html(card_prefix)
    safe_a = escape_html(record_a)
    safe_b = escape_html(record_b)
    safe_common = escape_html(common_terms)
    score_display = format_score_for_display(score, threshold=threshold, is_subthreshold=is_subthreshold)
    sem_display = (
        format_score_for_display(semantic_score, threshold=threshold, is_subthreshold=is_subthreshold)
        if semantic_score is not None
        else None
    )
    cutoff_note = ""
    if is_subthreshold and threshold is not None and len(score_display) > 4:
        cutoff_note = f' <span style="color:#B7791F; font-weight:500;">(&lt; {float(threshold):.2f} cutoff)</span>'

    label_a = (
        f'A <span style="font-weight:500; font-size:0.8rem; color:#64748B;">(Record #{escape_html(pos_a)})</span>:'
        if pos_a is not None
        else "A:"
    )
    label_b = (
        f'B <span style="font-weight:500; font-size:0.8rem; color:#64748B;">(Record #{escape_html(pos_b)})</span>:'
        if pos_b is not None
        else "B:"
    )

    strength_pill = (
        f'<span class="strength-pill">{escape_html(strength_label)}</span>'
        if strength_label
        else ""
    )

    hybrid_sections = []
    if review_reason_text:
        review_reason = f"Recommended ({escape_html(review_reason_text)})"
    elif detected_signals:
        review_reason = "Recommended (critical differences)"
    else:
        review_reason = "Recommended (borderline similarity)"

    if semantic_score is not None:
        review_badge = ""
        if review_status_text:
            review_badge = f' | <strong style="color:#475569;">Human Review:</strong> <span style="color:#475569;">{escape_html(review_status_text)}</span>'
        elif human_review_recommended is True:
            review_color = "#C24141" if detected_signals else "#B7791F"
            review_badge = f' | <strong style="color:{review_color};">Human Review:</strong> <span style="color:#172033;">{review_reason}</span>'
        elif human_review_recommended is False:
            review_badge = ' | <strong style="color:#64748B;">Human Review:</strong> <span style="color:#64748B;">Not required</span>'
        hybrid_sections.append(
            f'<div style="margin-top:0.55rem; font-size:0.84rem; color:#64748B;">'
            f'<strong style="color:#172033;">Hybrid Score:</strong> {score_display}{cutoff_note} | '
            f'<strong style="color:#172033;">Semantic Similarity:</strong> {sem_display}{review_badge}'
            f'</div>'
        )
    elif human_review_recommended is not None:
        if review_status_text:
            review_text = escape_html(review_status_text)
            review_color = "#475569"
        else:
            review_text = review_reason if human_review_recommended else "Not required"
            review_color = "#B7791F" if human_review_recommended else "#64748B"
        hybrid_sections.append(
            f'<div style="margin-top:0.55rem; font-size:0.84rem; color:#64748B;">'
            f'<strong style="color:#172033;">Human Review:</strong> <span style="color:{review_color};">{review_text}</span>'
            f'</div>'
        )

    if review_reason_text and is_subthreshold:
        hybrid_sections.append(
            f'<div class="candidate-callout">'
            f'<strong style="color:#B7791F;">Review Reason:</strong> '
            f'<span style="color:#172033;">{escape_html(review_reason_text)}</span> '
            f'<span style="color:#64748B;">&mdash; Excluded from automatic duplicate clusters.</span>'
            f'</div>'
        )

    if detected_signals is not None:
        if detected_signals:
            sig_parts = []
            for sig in detected_signals:
                if isinstance(sig, dict):
                    sig_type = sig.get("signal_type", "difference")
                    det_a = sig.get("detail_a", "")
                    det_b = sig.get("detail_b", "")
                else:
                    sig_type = getattr(sig, "signal_type", "difference")
                    det_a = getattr(sig, "detail_a", "")
                    det_b = getattr(sig, "detail_b", "")
                sig_parts.append(f"{escape_html(sig_type)} ({escape_html(det_a)} != {escape_html(det_b)})")
            sig_html = "; ".join(sig_parts)
            sig_color = "#C24141"
        else:
            sig_html = "None detected"
            sig_color = "#64748B"
        hybrid_sections.append(
            f'<div style="margin-top:0.35rem; font-size:0.84rem; color:#64748B;">'
            f'<strong style="color:#172033;">Critical Differences:</strong> <span style="color:{sig_color};">{sig_html}</span>'
            f'</div>'
        )

    if risk_flags:
        flags_html = " | ".join(escape_html(flag) for flag in risk_flags)
        hybrid_sections.append(
            f'<div style="margin-top:0.35rem; font-size:0.82rem; color:#C24141;">'
            f'<strong style="color:#C24141;">Risk Flags:</strong> {flags_html}'
            f'</div>'
        )

    hybrid_html = "".join(hybrid_sections)
    if side_by_side:
        records_block = (
            f'<div class="match-records-grid">'
            f'<div class="match-record-pane"><strong style="color:#475569;">{label_a}</strong> {safe_a}</div>'
            f'<div class="match-record-pane"><strong style="color:#475569;">{label_b}</strong> {safe_b}</div>'
            f'</div>'
        )
    else:
        records_block = (
            f'<div style="margin-bottom:0.4rem;"><strong style="color:#475569;">{label_a}</strong> {safe_a}</div>'
            f'<div><strong style="color:#475569;">{label_b}</strong> {safe_b}</div>'
        )

    return f"""
    <div class="match-card">
        <div class="match-header">
            <span style="font-weight:600; color:#315EAA; font-size:0.95rem;">{safe_prefix} #{int(match_number)}</span>
            <div style="display:flex; align-items:center; flex-wrap:wrap; gap:6px;">
                {strength_pill}
                <span class="match-badge {safe_badge}">{safe_level} ({score_display})</span>
            </div>
        </div>
        <div class="match-text-container">
            {records_block}
            <div style="margin-top:0.75rem; font-size:0.84rem; color:#64748B;">
                <strong style="color:#475569;">Overlap terms:</strong> <span>{safe_common}</span>
            </div>
            {hybrid_html}
        </div>
    </div>
    """


def build_graph_node_attrs(text, max_label_length=30):
    """Return (canvas_label, escaped_tooltip_title) for a PyVis graph node.

    Canvas labels are drawn literally by Vis.js (not parsed as HTML), so they
    remain unescaped to avoid literal entity codes on the graph canvas.
    Tooltip titles can be assigned to DOM innerHTML by PyVis when 'href' is
    present, so they are always HTML-escaped.
    """
    raw_text = "" if text is None else str(text)
    if len(raw_text) > max_label_length:
        label_text = raw_text[: max_label_length - 3] + "..."
    else:
        label_text = raw_text
    return label_text, escape_html(raw_text)


def format_csv_column_label(headers, col_idx, original_column_count=None):
    """Return (display_label, is_synthetic) distinguishing original headers from generated labels."""
    raw_header = headers[col_idx] if col_idx < len(headers) else ""
    if str(raw_header).strip():
        return str(raw_header), False
    if original_column_count is not None and col_idx >= int(original_column_count):
        return f"Extra field {col_idx + 1} (no header)", True
    return f"Column {col_idx + 1} (empty header)", True


def build_csv_row_card_html(
    row,
    headers,
    status_text=None,
    badge_class="badge-low",
    differing_col_indices=None,
    is_retained=False,
    original_column_count=None,
):
    """Build a readable HTML card displaying every original header and cell for one CsvRowRecord."""
    diff_cols = frozenset(int(idx) for idx in (differing_col_indices or ()))
    field_rows = []
    for col_idx, cell_value in enumerate(row.cells):
        header_label, is_synthetic = format_csv_column_label(
            headers,
            col_idx,
            original_column_count=original_column_count,
        )
        is_diff = col_idx in diff_cols
        if cell_value == "":
            cell_html = '<span class="csv-cell-empty">(empty)</span>'
        else:
            cell_html = f'<span class="csv-cell-value">{escape_html(cell_value)}</span>'

        label_style = ' style="font-style:italic; color:#64748B;"' if is_synthetic else ""
        diff_pill = '<span class="csv-diff-pill">Differs</span>' if is_diff else ""
        row_cls = "csv-field-row csv-field-diff" if is_diff else "csv-field-row"
        field_rows.append(
            f'<div class="{row_cls}">'
            f'<div class="csv-field-label"><span{label_style}>{escape_html(header_label)}</span>{diff_pill}</div>'
            f'<div class="csv-field-val">{cell_html}</div>'
            f'</div>'
        )
    status_pill = (
        f'<span class="match-badge {escape_html(badge_class)}">{escape_html(status_text)}</span>'
        if status_text
        else ""
    )
    card_cls = "match-card csv-row-card csv-row-card-retained" if is_retained else "match-card csv-row-card"
    return f"""
    <div class="{card_cls}">
        <div class="match-header" style="margin-bottom:0.45rem; padding-bottom:0.4rem;">
            <strong style="color:#1D4ED8; font-size:0.9rem;">Record #{int(row.record_number)}</strong>
            {status_pill}
        </div>
        {''.join(field_rows)}
    </div>
    """
