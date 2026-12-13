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


def build_cluster_card_html(group_number, items, keywords):
    """Build a dark-theme cluster card HTML block with escaped items and keywords."""
    badge_elements = "".join(
        f'<span class="keyword-badge">#{escape_html(kw)}</span>'
        for kw in keywords
    )
    group_items_html = "".join(
        f'<div class="group-item">• {escape_html(item)}</div>'
        for item in items
    )
    return f"""
    <div class="group-card">
        <div class="group-title">
            <span style="color:#6366F1;">📦</span> Group {int(group_number)} <span style="font-size:0.8rem; font-weight:400; color:#64748B; margin-left:10px;">({len(items)} matching items)</span>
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
):
    """Build a dark-theme match diagnostic card HTML block with escaped records."""
    safe_badge = escape_html(badge_style)
    safe_level = escape_html(level_text)
    safe_a = escape_html(record_a)
    safe_b = escape_html(record_b)
    safe_common = escape_html(common_terms)

    return f"""
    <div class="match-card">
        <div class="match-header">
            <span style="font-weight:600; color:#818CF8; font-size:0.95rem;">Match #{int(match_number)}</span>
            <span class="match-badge {safe_badge}">{safe_level} ({float(score):.2f})</span>
        </div>
        <div class="match-text-container">
            <div style="margin-bottom:0.4rem;"><strong style="color:#64748B;">A:</strong> {safe_a}</div>
            <div><strong style="color:#64748B;">B:</strong> {safe_b}</div>
            <div style="margin-top:0.8rem; font-size:0.85rem; color:#64748B;">
                <strong style="color:#94A3B8;">Overlap terms:</strong> <span style="color:#94A3B8;">{safe_common}</span>
            </div>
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
