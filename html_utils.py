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


def build_cluster_card_html(group_number, items, keywords, item_positions=None):
    """Build a cluster card HTML block with escaped items and keywords."""
    badge_elements = "".join(
        f'<span class="keyword-badge">#{escape_html(kw)}</span>'
        for kw in keywords
    )
    group_item_parts = []
    for idx, item in enumerate(items):
        pos = (
            item_positions[idx]
            if item_positions is not None and idx < len(item_positions)
            else None
        )
        pos_badge = (
            f' <span style="font-size:0.78rem; color:#64748B; margin-left:6px;">(Record #{escape_html(pos)})</span>'
            if pos is not None
            else ""
        )
        group_item_parts.append(
            f'<div class="group-item">• {escape_html(item)}{pos_badge}</div>'
        )
    group_items_html = "".join(group_item_parts)
    return f"""
    <div class="group-card">
        <div class="group-title">
            <span style="color:#315EAA;">●</span> Group {int(group_number)} <span style="font-size:0.82rem; font-weight:500; color:#64748B; margin-left:8px;">({len(items)} matching items)</span>
        </div>
        {group_items_html}
        <div class="badge-container">
            {badge_elements}
        </div>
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
):
    """Build a match diagnostic card HTML block with escaped records."""
    safe_badge = escape_html(badge_style)
    safe_level = escape_html(level_text)
    safe_prefix = escape_html(card_prefix)
    safe_a = escape_html(record_a)
    safe_b = escape_html(record_b)
    safe_common = escape_html(common_terms)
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

    hybrid_sections = []
    if review_reason_text:
        review_reason = f"Recommended ({escape_html(review_reason_text)})"
    elif detected_signals:
        review_reason = "Recommended (critical differences)"
    else:
        review_reason = "Recommended (borderline similarity)"

    if semantic_score is not None:
        review_badge = ""
        if human_review_recommended is True:
            review_color = "#C24141" if detected_signals else "#B7791F"
            review_badge = f' | <strong style="color:{review_color};">Human Review:</strong> <span style="color:#172033;">{review_reason}</span>'
        elif human_review_recommended is False:
            review_badge = ' | <strong style="color:#64748B;">Human Review:</strong> <span style="color:#64748B;">Not required</span>'
        hybrid_sections.append(
            f'<div style="margin-top:0.55rem; font-size:0.84rem; color:#64748B;">'
            f'<strong style="color:#172033;">Hybrid Score:</strong> {float(score):.2f} | '
            f'<strong style="color:#172033;">Semantic Similarity:</strong> {float(semantic_score):.2f}{review_badge}'
            f'</div>'
        )
    elif human_review_recommended is not None:
        review_text = review_reason if human_review_recommended else "Not required"
        review_color = "#B7791F" if human_review_recommended else "#64748B"
        hybrid_sections.append(
            f'<div style="margin-top:0.55rem; font-size:0.84rem; color:#64748B;">'
            f'<strong style="color:#172033;">Human Review:</strong> <span style="color:{review_color};">{review_text}</span>'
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

    return f"""
    <div class="match-card">
        <div class="match-header">
            <span style="font-weight:600; color:#315EAA; font-size:0.95rem;">{safe_prefix} #{int(match_number)}</span>
            <span class="match-badge {safe_badge}">{safe_level} ({float(score):.2f})</span>
        </div>
        <div class="match-text-container">
            <div style="margin-bottom:0.4rem;"><strong style="color:#475569;">{label_a}</strong> {safe_a}</div>
            <div><strong style="color:#475569;">{label_b}</strong> {safe_b}</div>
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
