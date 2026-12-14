import streamlit as st
import pandas as pd
import json
from sklearn.metrics.pairwise import cosine_similarity
import yake
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import textwrap

from graph_utils import MAX_GRAPH_EDGES, MAX_GRAPH_NODES, select_graph_subgraph
from html_utils import (
    build_cluster_card_html,
    build_graph_node_attrs,
    build_match_card_html,
    clean_html_for_markdown,
)
from hybrid_matching import analyze_pair
from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer
from pipeline_utils import run_analysis_pipeline, PipelineExecutionError, validate_records_for_analysis, compute_connected_clusters, classify_match_severity, extract_threshold_pairs, extract_conflict_review_pairs, extract_semantic_candidate_review_pairs
from text_utils import clean_text
from translation_utils import STATUS_SKIPPED_DISABLED, translate_records
from upload_utils import (
    UploadValidationError,
    parse_csv_bytes,
    parse_manual_records,
    parse_pdf_bytes,
    read_uploaded_file_bytes,
)

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="DupDetector AI | Enterprise Semantic Analytics Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CACHED AI RESOURCES (Lazy-loaded on analysis execution; failures are not cached)
@st.cache_resource
def load_transformer_model():
    return load_sentence_transformer(DEFAULT_MODEL_NAME)


@st.cache_resource
def _get_yake_extractor():
    return yake.KeywordExtractor(lan="en", top=3)


def clear_analysis_state():
    """Reset computed analysis state so failed runs do not display stale results."""
    st.session_state['embeddings'] = None
    st.session_state['similarity_matrix'] = None
    st.session_state['hybrid_matrix'] = None
    st.session_state['pair_analyses'] = {}
    st.session_state['cleaned_data'] = None
    st.session_state['original_data'] = None
    st.session_state['record_indices'] = None
    st.session_state['keywords'] = {}
    st.session_state['translation_summary'] = None
    st.session_state['_cached_graph_key'] = None
    st.session_state['_cached_graph_html'] = None

# 3. GLOBAL HTML RENDER ENGINE (Prevents markdown code-block escapes)
def render_html(html_str):
    """
    Cleans leading/trailing whitespace from each line and filters empty lines
    to prevent the Streamlit Markdown engine from treating HTML tags as
    indented code blocks. Callers must only pass trusted structural HTML with
    any user-controlled text pre-escaped via html_utils.escape_html().
    """
    cleaned_html = clean_html_for_markdown(html_str)
    st.markdown(cleaned_html, unsafe_allow_html=True)

# 4. ENTERPRISE LIGHT DESIGN SYSTEM CSS
st.markdown("""
<style>
    /* Typography & Base Surfaces (no external CDN dependency) */
    html, body, [class*="css"], div[class*="st-"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }

    .stApp {
        background-color: #F7F8FA !important;
        color: #172033 !important;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1280px !important;
    }

    /* Hide Default Streamlit Chrome */
    header[data-testid="stHeader"] {
        visibility: hidden !important;
        height: 0% !important;
    }
    footer {
        visibility: hidden !important;
    }
    div[data-testid="stDecoration"] {
        display: none !important;
    }

    /* Sidebar Surface & Controls */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E5E9F0 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label {
        color: #172033 !important;
    }

    section[data-testid="stSidebar"] .brand-sidebar {
        padding: 0.75rem 0 0.9rem 0;
        border-bottom: 1px solid #E5E9F0;
        margin-bottom: 1.25rem;
    }

    /* Input Source Selector Cards */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label > div:first-child {
        display: none !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 10px !important;
        padding: 4px 0 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label {
        background: #FFFFFF !important;
        border: 1px solid #E5E9F0 !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: border-color 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        width: 100% !important;
        box-shadow: 0 1px 2px rgba(23, 32, 51, 0.03) !important;
        position: relative;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
        border-color: #315EAA !important;
        background: #F8FAFC !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:has(input[type="radio"]:checked) {
        border-color: #315EAA !important;
        background: #F3F6FC !important;
        box-shadow: inset 0 0 0 1px rgba(49, 94, 170, 0.25) !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:has(input[type="radio"]:checked)::before {
        content: "";
        position: absolute;
        top: 14px;
        right: 14px;
        width: 8px;
        height: 8px;
        background-color: #315EAA;
        border-radius: 50%;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(1)::after {
        content: "Paste or edit records line-by-line.";
        font-size: 0.78rem !important;
        color: #64748B !important;
        margin-top: 4px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(2)::after {
        content: "Batch analyze records from the first CSV column.";
        font-size: 0.78rem !important;
        color: #64748B !important;
        margin-top: 4px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(3)::after {
        content: "Extract and analyze text lines from a PDF.";
        font-size: 0.78rem !important;
        color: #64748B !important;
        margin-top: 4px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label [data-testid="stMarkdownContainer"] p {
        font-size: 0.94rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
        margin: 0 !important;
    }

    .input-card-header {
        margin: 1rem 0 0.5rem 0;
    }
    .input-card-header h4 {
        margin: 0 0 2px 0 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
    }
    .input-card-header p {
        margin: 0 !important;
        font-size: 0.78rem !important;
        color: #64748B !important;
        line-height: 1.4 !important;
    }
    .input-meta-pill {
        display: inline-block;
        margin-top: 6px;
        padding: 3px 9px;
        border-radius: 6px;
        background: #F1F5F9;
        border: 1px solid #E5E9F0;
        color: #475569;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* TextArea & File Uploader */
    div[data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E9F0 !important;
        border-radius: 8px !important;
        color: #172033 !important;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        font-size: 0.82rem !important;
        padding: 12px !important;
        line-height: 1.55 !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #315EAA !important;
        box-shadow: 0 0 0 2px rgba(49, 94, 170, 0.16) !important;
    }

    div[data-testid="stFileUploader"] {
        background-color: #F7F8FA !important;
        border: 1px dashed #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 16px !important;
        transition: border-color 0.2s ease, background-color 0.2s ease !important;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #315EAA !important;
        background-color: #F3F6FC !important;
    }
    div[data-testid="stFileUploader"] section,
    div[data-testid="stFileUploader"] small,
    div[data-testid="stFileUploader"] span {
        color: #475569 !important;
    }

    /* Primary Action Button */
    div.stButton > button[kind="primary"] {
        background-color: #315EAA !important;
        background-image: none !important;
        border: 1px solid #2A5091 !important;
        border-radius: 8px !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        padding: 11px 18px !important;
        box-shadow: 0 1px 2px rgba(23, 32, 51, 0.08) !important;
        transition: background-color 0.2s ease, box-shadow 0.2s ease !important;
        width: 100% !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #274D8C !important;
        background-image: none !important;
        box-shadow: 0 3px 8px rgba(49, 94, 170, 0.22) !important;
    }

    .sidebar-brand-mark {
        width: 10px;
        height: 10px;
        background-color: #315EAA;
        border-radius: 3px;
        display: inline-block;
        flex-shrink: 0;
    }

    /* Application Header */
    .hero-container {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 12px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1.5rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.05);
    }

    .hero-content {
        flex: 2;
        min-width: 280px;
    }

    .hero-logo-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
    }

    .hero-badge {
        background: #EEF2FA;
        border: 1px solid #D5E0F2;
        color: #315EAA;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 6px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .hero-status {
        color: #16845B;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    .status-dot {
        width: 7px;
        height: 7px;
        background-color: #16845B;
        border-radius: 50%;
        display: inline-block;
    }

    .hero-title {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        margin: 0 0 6px 0 !important;
        letter-spacing: -0.02em !important;
        line-height: 1.2 !important;
        color: #172033 !important;
    }

    .hero-title .highlight {
        color: #315EAA !important;
    }

    .hero-subtitle {
        font-size: 0.95rem !important;
        color: #64748B !important;
        margin: 0 !important;
        font-weight: 400 !important;
        line-height: 1.5 !important;
    }

    .hero-stats {
        flex: 1.4;
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        justify-content: flex-end;
        min-width: 260px;
    }

    .spec-card {
        background: #F7F8FA !important;
        border: 1px solid #E5E9F0 !important;
        padding: 11px 14px !important;
        border-radius: 8px !important;
        text-align: left !important;
        min-width: 120px !important;
        flex: 1 !important;
    }

    .spec-value {
        font-size: 1rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
        margin-bottom: 2px !important;
    }

    .spec-label {
        font-size: 0.7rem !important;
        color: #64748B !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }

    /* Welcome / Empty State Layout */
    .welcome-section {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 12px;
        padding: 1.5rem 1.6rem;
        height: 100%;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }
    .welcome-heading {
        color: #172033 !important;
        font-size: 1.15rem !important;
        font-weight: 600 !important;
        margin-top: 0 !important;
        margin-bottom: 0.6rem !important;
        letter-spacing: -0.01em !important;
    }
    .welcome-desc {
        color: #64748B;
        font-size: 0.9rem;
        line-height: 1.55;
        margin-bottom: 1.25rem;
    }
    .architecture-diagram-container {
        background: #F7F8FA;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 1rem;
        display: flex;
        justify-content: center;
        align-items: center;
    }
    .welcome-feature-card {
        display: flex;
        gap: 0.9rem;
        background: #F7F8FA;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 0.95rem 1rem;
        margin-bottom: 0.8rem;
    }
    .feature-icon {
        font-size: 1.1rem;
        background: #EEF2FA;
        color: #315EAA;
        border-radius: 8px;
        width: 38px;
        height: 38px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid #D5E0F2;
        flex-shrink: 0;
        font-weight: 600;
    }
    .feature-text {
        flex: 1;
    }
    .feature-text h4 {
        color: #172033 !important;
        margin: 0 0 3px 0 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
    }
    .feature-text p {
        color: #64748B;
        margin: 0 !important;
        font-size: 0.8rem !important;
        line-height: 1.45 !important;
    }

    /* KPI Cards Grid */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        text-align: left;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 3px;
    }
    .kpi-card-blue::before {
        background: #315EAA;
    }
    .kpi-card-amber::before {
        background: #16845B;
    }
    .kpi-card-emerald::before {
        background: #315EAA;
    }
    .kpi-card-review::before {
        background: #B7791F;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.15;
        margin-bottom: 0.25rem;
        color: #172033;
        letter-spacing: -0.02em;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748B;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .kpi-subtext {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 4px;
    }

    /* Tabs Navigation */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.25rem !important;
        border-bottom: 1px solid #E5E9F0 !important;
        padding-bottom: 0 !important;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 6px 6px 0 0 !important;
        padding: 10px 16px !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #64748B !important;
        transition: color 0.15s ease, background-color 0.15s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #172033 !important;
        background-color: #EEF2F7 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #315EAA !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #315EAA !important;
    }

    .section-heading {
        color: #172033;
        font-size: 1.15rem;
        font-weight: 600;
        margin: 1.1rem 0 0.35rem 0;
    }
    .section-desc {
        color: #64748B;
        font-size: 0.88rem;
        line-height: 1.5;
        margin: 0 0 1rem 0;
    }

    /* Status Legend Bar */
    .status-legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 1rem;
        padding: 10px 14px;
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        align-items: center;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        color: #475569;
        font-weight: 500;
    }
    .status-swatch {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Cluster Group Cards */
    .group-card {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-left: 4px solid #315EAA;
        border-radius: 10px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }
    .group-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #172033;
        margin-bottom: 0.7rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .group-item {
        font-size: 0.9rem;
        color: #172033;
        padding: 0.5rem 0;
        border-bottom: 1px solid #E5E9F0;
        line-height: 1.5;
    }
    .group-item:last-of-type {
        border-bottom: none;
    }

    /* Keyword Badges */
    .badge-container {
        margin-top: 0.75rem;
    }
    .keyword-badge {
        display: inline-block;
        background: #F1F5F9;
        color: #315EAA;
        border: 1px solid #E5E9F0;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }

    /* Match & Review Cards */
    .match-card {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }
    .match-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 0.75rem;
        padding-bottom: 0.6rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .match-text-container {
        font-size: 0.9rem;
        color: #172033;
        line-height: 1.55;
    }
    .match-badge {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 6px;
        letter-spacing: 0.02em;
    }
    .badge-high {
        background-color: #ECFDF5 !important;
        color: #16845B !important;
        border: 1px solid #A7F3D0 !important;
    }
    .badge-medium {
        background-color: #EBF4F0 !important;
        color: #16845B !important;
        border: 1px solid #BEE3D3 !important;
    }
    .badge-low {
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        border: 1px solid #CBD5E1 !important;
    }
    .badge-review {
        background-color: #FEF7EC !important;
        color: #B7791F !important;
        border: 1px solid #F3D9B1 !important;
    }
    .badge-danger {
        background-color: #FEF2F2 !important;
        color: #C24141 !important;
        border: 1px solid #FECACA !important;
    }

    /* Graph Legend */
    .graph-legend-container {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        padding: 8px 14px;
        border-radius: 8px;
        width: fit-content;
        margin-bottom: 0.75rem;
    }
    .legend-item {
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 0.8rem;
        color: #475569;
    }
    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #FFFFFF;
        border: 2px solid #315EAA;
        display: inline-block;
    }
    .legend-line {
        width: 22px;
        height: 2px;
        background: #315EAA;
        display: inline-block;
    }

    /* Streamlit Notifications & Widgets */
    div[data-testid="stNotification"] {
        background: #FFFFFF !important;
        border: 1px solid #E5E9F0 !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 2px rgba(23, 32, 51, 0.04) !important;
    }
    div[data-testid="stNotification"] [data-testid="stNotificationContent"] {
        color: #172033 !important;
    }

    div[data-testid="stSlider"] div[data-testid="stWidgetLabel"] p,
    div[data-testid="stCheckbox"] label p {
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        color: #172033 !important;
    }

    /* Graph Container Framing */
    div[data-testid="stIFrame"] iframe {
        border: 1px solid #E5E9F0 !important;
        border-radius: 10px !important;
    }
</style>
""", unsafe_allow_html=True)

# 5. PROCESSING HELPER FUNCTIONS
def safe_translate(text, consent_enabled=False):
    summary = translate_records([text], consent_enabled=consent_enabled)
    if not summary.results:
        return text
    return summary.results[0].translated_text

def extract_keywords(text):
    try:
        kw_extractor = _get_yake_extractor()
        keywords = kw_extractor.extract_keywords(text)
        return [kw[0] for kw in keywords]
    except (ValueError, IndexError, ZeroDivisionError, RuntimeError):
        return []

def create_graph(data, similarity_matrix, threshold, height=520, max_nodes=None, max_edges=None):
    from graph_utils import MAX_GRAPH_EDGES, MAX_GRAPH_NODES, select_graph_subgraph

    node_limit = MAX_GRAPH_NODES if max_nodes is None else max_nodes
    edge_limit = MAX_GRAPH_EDGES if max_edges is None else max_edges
    selection = select_graph_subgraph(
        data,
        similarity_matrix,
        threshold,
        max_nodes=node_limit,
        max_edges=edge_limit,
    )

    G = nx.Graph()

    for i in selection.selected_nodes:
        label_text, safe_title = build_graph_node_attrs(data[i])
        # Pass the Outfit font and clean styling to elements directly
        G.add_node(i, label=label_text, title=safe_title)

    for i, j, score in selection.selected_edges:
        G.add_edge(i, j, weight=float(round(score, 2)), title=f"Cosine Similarity: {score:.2f}")

    # Keep dark canvas inside PyVis for high node contrast while updating typography
    net = Network(
        height=f"{height}px",
        width="100%",
        bgcolor="#070A10",
        font_color="#E2E8F0",
        cdn_resources="in_line",
    )
    net.from_nx(G)

    large_graph = selection.shown_nodes > 40 or selection.shown_edges > 60
    edge_smooth = {"enabled": False} if large_graph else {"enabled": True, "type": "dynamic"}

    options = {
        "nodes": {
            "borderWidth": 2,
            "borderWidthSelected": 4,
            "color": {
                "border": "#6366F1",
                "background": "#090D16",
                "highlight": {
                    "border": "#34D399",
                    "background": "#059669"
                }
            },
            "font": {
                "color": "#E2E8F0",
                "size": 12,
                "face": "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
            },
            "shape": "dot",
            "size": 18
        },
        "edges": {
            "color": {
                "color": "rgba(99, 102, 241, 0.3)",
                "highlight": "#34D399",
                "inherit": False
            },
            "smooth": edge_smooth,
        },
        "physics": {
            "enabled": True,
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -2500,
                "centralGravity": 0.35,
                "springLength": 95,
                "springConstant": 0.04,
                "damping": 0.09,
                "avoidOverlap": 0.1
            },
            "minVelocity": 0.75,
            "stabilization": {
                "enabled": True,
                "iterations": 150,
                "updateInterval": 25,
                "fit": True
            }
        }
    }
    net.set_options(json.dumps(options))
    return net.generate_html()

# 6. SIDEBAR CONTROLS SECTION
with st.sidebar:
    render_html("""
    <div class="brand-sidebar">
        <div style="display:flex; align-items:center; gap:9px;">
            <span class="sidebar-brand-mark"></span>
            <h2 style='margin:0; font-weight:700; color:#172033; font-size:1.3rem; letter-spacing:-0.02em;'>DupDetector <span style="color:#315EAA;">AI</span></h2>
        </div>
        <p style='margin:4px 0 0 0; color:#64748B; font-size:0.74rem; font-weight:500;'>Semantic Deduplication &amp; Review</p>
    </div>
    """)

    st.subheader("Data Input")
    option = st.radio(
        "Select Input Source",
        ["Manual Feed", "CSV Spreadsheet", "PDF Document"],
        label_visibility="collapsed"
    )

    data = []
    input_validation_error = False

    if option == "Manual Feed":
        render_html("""
        <div class="input-card-header">
            <h4>Manual Text Input</h4>
            <p>Enter one record per line. Blank lines are skipped automatically.</p>
        </div>
        """)
        user_input = st.text_area(
            "Records Input",
            value="The weather is very sunny and warm today.\nIt is extremely bright, sunny, and warm outside.\nMachine learning models require a lot of computational power.\nTraining neural networks is computationally expensive.\nEl clima está muy soleado hoy.\nDesigning databases requires normal form scaling.",
            height=175,
            label_visibility="collapsed"
        )
        if user_input:
            try:
                data = parse_manual_records(user_input)
                if data:
                    render_html(f'<span class="input-meta-pill">{len(data)} record(s) ready</span>')
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"{exc}")

    elif option == "CSV Spreadsheet":
        render_html("""
        <div class="input-card-header">
            <h4>CSV File Upload</h4>
            <p>Upload a UTF-8 .csv spreadsheet. The first column is extracted per row.</p>
        </div>
        """)
        file = st.file_uploader("Upload CSV File", type=["csv"], label_visibility="collapsed")
        if file:
            try:
                raw_bytes = read_uploaded_file_bytes(file, "CSV")
                data = parse_csv_bytes(raw_bytes)
                st.success(f"Loaded {len(data)} record(s) from CSV.")
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"{exc}")

    elif option == "PDF Document":
        render_html("""
        <div class="input-card-header">
            <h4>PDF Document Upload</h4>
            <p>Upload a searchable .pdf document. Text lines are extracted across pages.</p>
        </div>
        """)
        file = st.file_uploader("Upload PDF File", type=["pdf"], label_visibility="collapsed")
        if file:
            try:
                raw_bytes = read_uploaded_file_bytes(file, "PDF")
                data = parse_pdf_bytes(raw_bytes)
                st.success(f"Extracted {len(data)} line(s) from PDF.")
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"{exc}")

    st.markdown("<hr style='border-color: #E5E9F0; margin: 1.25rem 0 1rem 0;'>", unsafe_allow_html=True)
    st.subheader("Analysis Settings")
    threshold = st.slider(
        "Similarity Cutoff Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.75,
        step=0.05,
        help="Minimum hybrid score required for confirmed duplicate grouping (default: 0.75)."
    )

    allow_external_translation = st.checkbox(
        "Allow sending records that require translation to Google Translate",
        value=False,
    )
    st.caption(
        "Privacy notice: When unchecked, all analysis stays local using the multilingual model. "
        "When checked, non-English or ambiguous lines may be sent to Google Translate; avoid submitting confidential data."
    )

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
    run_pipeline = st.button("Run Duplicate Analysis", type="primary", use_container_width=True)

# 7. HEADER RENDER ENGINE
def render_hero_header(stats_html=None):
    if stats_html is None:
        stats_html = """
        <div class="spec-card" style="border-top: 3px solid #315EAA !important;">
            <div class="spec-value">MiniLM-L12-v2</div>
            <div class="spec-label">Embedding Model</div>
        </div>
        <div class="spec-card" style="border-top: 3px solid #16845B !important;">
            <div class="spec-value">Hybrid + Entity</div>
            <div class="spec-label">Conflict Guard</div>
        </div>
        <div class="spec-card" style="border-top: 3px solid #B7791F !important;">
            <div class="spec-value">Multilingual</div>
            <div class="spec-label">EN / HI / MR / ES</div>
        </div>
        """
    hero_html = f"""
    <div class="hero-container">
        <div class="hero-content">
            <div class="hero-logo-row">
                <span class="hero-badge">Enterprise Workspace</span>
                <span class="hero-status"><span class="status-dot"></span> Engine Ready</span>
            </div>
            <h1 class="hero-title">DupDetector <span class="highlight">AI</span></h1>
            <p class="hero-subtitle">Multilingual Semantic Deduplication, Critical-Conflict Protection &amp; Cluster Analytics</p>
        </div>
        <div class="hero-stats">
            {stats_html}
        </div>
    </div>
    """
    render_html(hero_html)

# Initialize Session State values to persist computed data
if 'run_id' not in st.session_state:
    st.session_state['run_id'] = 0
if 'embeddings' not in st.session_state:
    st.session_state['embeddings'] = None
if 'similarity_matrix' not in st.session_state:
    st.session_state['similarity_matrix'] = None
if 'hybrid_matrix' not in st.session_state:
    st.session_state['hybrid_matrix'] = None
if 'pair_analyses' not in st.session_state:
    st.session_state['pair_analyses'] = {}
if 'cleaned_data' not in st.session_state:
    st.session_state['cleaned_data'] = None
if 'original_data' not in st.session_state:
    st.session_state['original_data'] = None
if 'record_indices' not in st.session_state:
    st.session_state['record_indices'] = None
if 'keywords' not in st.session_state:
    st.session_state['keywords'] = {}
if 'translation_summary' not in st.session_state:
    st.session_state['translation_summary'] = None
if '_cached_graph_key' not in st.session_state:
    st.session_state['_cached_graph_key'] = None
if '_cached_graph_html' not in st.session_state:
    st.session_state['_cached_graph_html'] = None

# 8. EXECUTE PIPELINE OR RENDER INITIAL STATE
if run_pipeline:
    if input_validation_error:
        clear_analysis_state()
    elif not data:
        clear_analysis_state()
        st.warning("⚠️ Input channel is empty. Please feed records or upload documents in the sidebar.")
    else:
        with st.status("Executing De-duplication Pipeline...", expanded=True) as status_indicator:
            try:
                validate_records_for_analysis(data)
                status_indicator.write(f"🧠 Loading S-BERT semantic model ({DEFAULT_MODEL_NAME})...")
                model = load_transformer_model()
                result = run_analysis_pipeline(
                    records=data,
                    translate_fn=safe_translate,
                    clean_fn=clean_text,
                    encode_fn=model.encode,
                    similarity_fn=cosine_similarity,
                    keyword_fn=extract_keywords,
                    progress_callback=status_indicator.write,
                    batch_translate_fn=lambda recs: translate_records(
                        recs,
                        consent_enabled=allow_external_translation,
                    ),
                )
            except (UploadValidationError, ModelLoadError, PipelineExecutionError) as exc:
                clear_analysis_state()
                st.error(f"⚠️ {exc}")
                status_indicator.update(label="Pipeline Execution Failed", state="error")
            else:
                translation_summary = result.get("translation_summary")
                if not result["cleaned_data"]:
                    clear_analysis_state()
                    if translation_summary and translation_summary.fallback_count > 0:
                        st.error(
                            "No valid records remain after syntactic cleaning. "
                            f"External translation fell back to original text for {translation_summary.fallback_count} "
                            "record(s), which may have reduced multilingual text preservation."
                        )
                    else:
                        st.error("No valid records remain after syntactic cleaning.")
                    status_indicator.update(label="Pipeline Execution Failed", state="error")
                else:
                    # Update Session State variables
                    st.session_state['embeddings'] = result['embeddings']
                    st.session_state['similarity_matrix'] = result['similarity_matrix']
                    st.session_state['hybrid_matrix'] = result.get('hybrid_matrix')
                    st.session_state['pair_analyses'] = result.get('pair_analyses', {})
                    st.session_state['cleaned_data'] = result['cleaned_data']
                    st.session_state['original_data'] = result['original_data']
                    st.session_state['record_indices'] = result.get('record_indices')
                    st.session_state['keywords'] = result['keywords']
                    st.session_state['translation_summary'] = translation_summary
                    st.session_state['run_id'] += 1

                    status_indicator.update(label="✓ AI Pipeline Complete!", state="complete", expanded=False)

# RENDER ANALYTICS IF PRE-COMPUTED STATE IS DETECTED
if st.session_state['similarity_matrix'] is not None:
    original_data = st.session_state['original_data']
    cleaned_data = st.session_state['cleaned_data']
    raw_similarity_matrix = st.session_state['similarity_matrix']
    hybrid_matrix = st.session_state.get('hybrid_matrix')
    pair_analyses = st.session_state.get('pair_analyses') or {}
    similarity_matrix = hybrid_matrix if hybrid_matrix is not None else raw_similarity_matrix
    item_keywords = st.session_state['keywords']
    raw_record_indices = st.session_state.get('record_indices')
    if (
        isinstance(raw_record_indices, list)
        and len(raw_record_indices) == len(original_data)
    ):
        record_indices = raw_record_indices
    else:
        record_indices = list(range(len(original_data)))
    
    # 9. COMPUTE DYNAMIC CLUSTERS & METRICS AT SPECIFIED THRESHOLD
    groups = compute_connected_clusters(
        similarity_matrix,
        threshold,
        record_count=len(cleaned_data),
    )
            
    # Calculate key descriptive metrics
    total_records = len(original_data)
    total_groups = len(groups)
    
    detailed_pairs = extract_threshold_pairs(
        similarity_matrix,
        threshold,
        record_count=len(cleaned_data),
    )
    total_matches = len(detailed_pairs)
    blocked_review_pairs = extract_conflict_review_pairs(
        raw_similarity_matrix,
        similarity_matrix,
        pair_analyses,
        threshold,
        record_count=len(cleaned_data),
    )
    candidate_review_pairs = extract_semantic_candidate_review_pairs(
        raw_similarity_matrix,
        similarity_matrix,
        pair_analyses,
        threshold,
        record_count=len(cleaned_data),
    )

    total_reviews = len(blocked_review_pairs) + len(candidate_review_pairs)

    # Compile dynamic metrics cards for the header stats block
    stats_html = f"""
    <div class="spec-card" style="border-top: 3px solid #315EAA !important;">
        <div class="spec-value">{total_records}</div>
        <div class="spec-label">Records Analyzed</div>
    </div>
    <div class="spec-card" style="border-top: 3px solid #16845B !important;">
        <div class="spec-value">{total_matches}</div>
        <div class="spec-label">Confirmed Pairs</div>
    </div>
    <div class="spec-card" style="border-top: 3px solid #B7791F !important;">
        <div class="spec-value">{total_reviews}</div>
        <div class="spec-label">Review Items</div>
    </div>
    """

    # Render enterprise header
    render_hero_header(stats_html)

    # 10. KPI METRIC CARDS
    kpi_html = f"""
    <div class="kpi-container">
        <div class="kpi-card kpi-card-blue">
            <div class="kpi-value">{total_records}</div>
            <div class="kpi-label">Total Input Nodes</div>
            <div class="kpi-subtext">Cleaned records evaluated</div>
        </div>
        <div class="kpi-card kpi-card-amber">
            <div class="kpi-value">{total_matches}</div>
            <div class="kpi-label">Similar Matches (&ge; {threshold:.2f})</div>
            <div class="kpi-subtext">Auto-confirmed pairs</div>
        </div>
        <div class="kpi-card kpi-card-emerald">
            <div class="kpi-value">{total_groups}</div>
            <div class="kpi-label">Aggregated Clusters</div>
            <div class="kpi-subtext">Connected duplicate groups</div>
        </div>
        <div class="kpi-card kpi-card-review">
            <div class="kpi-value">{total_reviews}</div>
            <div class="kpi-label">Human Review Queue</div>
            <div class="kpi-subtext">{len(blocked_review_pairs)} critical &middot; {len(candidate_review_pairs)} candidate</div>
        </div>
    </div>
    """
    render_html(kpi_html)

    translation_summary = st.session_state.get('translation_summary')
    if translation_summary and translation_summary.fallback_count > 0:
        reason_summary = ", ".join(
            f"{reason}: {count}"
            for reason, count in sorted(translation_summary.failure_reasons.items())
        )
        st.warning(
            f"⚠️ Translation fell back to original text for {translation_summary.fallback_count} "
            f"of {translation_summary.total} record(s) ({reason_summary}). "
            "Multilingual matching accuracy may be reduced."
        )
    elif translation_summary and any(
        res.status == STATUS_SKIPPED_DISABLED and not res.original_text.isascii()
        for res in translation_summary.results
    ):
        st.info(
            "ℹ️ Non-ASCII records were analyzed without external translation because "
            "Google Translate consent is disabled. Native multilingual semantic matching "
            f"uses `{DEFAULT_MODEL_NAME}` directly; enable external translation in the "
            "sidebar if English-translated normalization is also desired."
        )
    
    # 11. TABS NAVIGATION PANEL
    tab1, tab2, tab3, tab4 = st.tabs([
        "Duplicate Clusters",
        "Similarity Network Graph",
        "Matched & Review Pairs",
        "Cosine Similarity Matrix"
    ])

    # TAB 1: DUPLICATE CLUSTERS
    with tab1:
        render_html("<h3 class='section-heading'>Cluster Analysis Groups</h3>")
        render_html(
            f"<p class='section-desc'>Records grouped by connected semantic similarity at or above the set cutoff parameter (Score &ge; {threshold:.2f}). Critical-difference pairs are excluded automatically and surfaced for human review.</p>"
        )
        
        max_displayed_groups = 100
        if not groups:
            st.info("No duplicate groups found with the current similarity cutoff threshold. Try adjusting the parameter slider in the sidebar.")
        else:
            for idx, group in enumerate(groups[:max_displayed_groups]):
                # Gather keywords from all items in this cluster
                all_group_kws = []
                for node_idx in group:
                    all_group_kws.extend(item_keywords.get(node_idx, []))
                unique_group_kws = list(dict.fromkeys(all_group_kws))[:5]
                
                group_items = [original_data[i] for i in group]
                group_positions = [record_indices[i] + 1 for i in group]
                render_html(
                    build_cluster_card_html(
                        idx + 1,
                        group_items,
                        unique_group_kws,
                        item_positions=group_positions,
                    )
                )
            if len(groups) > max_displayed_groups:
                st.info(f"Showing first {max_displayed_groups} of {len(groups)} duplicate groups.")
                
    # TAB 2: SIMILARITY NETWORK GRAPH
    with tab2:
        render_html("<h3 class='section-heading'>Similarity Network Topology</h3>")
        render_html("<p class='section-desc'>Nodes represent input records and edges indicate confirmed hybrid similarity links. Click any node to focus on its directly connected duplicates.</p>")

        # Legend and Maximize Control bar for graph
        graph_ctrl_cols = st.columns([1.2, 0.8], gap="medium")
        with graph_ctrl_cols[0]:
            render_html("""
            <div class="graph-legend-container">
                <div class="legend-item"><span class="legend-dot"></span> Record Node</div>
                <div class="legend-item"><span class="legend-line"></span> Semantic Link (Score &ge; Threshold)</div>
            </div>
            """)

        with graph_ctrl_cols[1]:
            expand_graph = st.checkbox("Expand Graph Height", value=False)

        # Select Graph Height dynamically based on maximize checkbox
        graph_height = 700 if expand_graph else 520

        graph_selection = select_graph_subgraph(original_data, similarity_matrix, threshold)
        if graph_selection.is_truncated:
            st.info(
                f"Graph visualization is capped at {MAX_GRAPH_NODES} nodes and {MAX_GRAPH_EDGES} edges "
                f"for responsive rendering: showing {graph_selection.shown_nodes} of {graph_selection.total_nodes} nodes "
                f"and {graph_selection.shown_edges} of {graph_selection.total_edges} qualifying edges "
                "(prioritizing duplicate clusters and strongest hybrid-similarity links). "
                f"Visualization limits apply to this graph only — KPIs, clusters, matched pairs, and similarity scores reflect all {graph_selection.total_nodes} records."
            )

        # Reuse cached Graph HTML across unrelated UI reruns unless run_id/threshold/height changed
        graph_cache_key = (
            st.session_state.get('run_id'),
            float(threshold),
            int(graph_height),
        )
        if (
            st.session_state.get('_cached_graph_key') == graph_cache_key
            and st.session_state.get('_cached_graph_html')
        ):
            graph_html = st.session_state['_cached_graph_html']
        else:
            graph_html = create_graph(original_data, similarity_matrix, threshold, height=graph_height)
            st.session_state['_cached_graph_key'] = graph_cache_key
            st.session_state['_cached_graph_html'] = graph_html

        components.html(graph_html, height=graph_height + 10)

    # TAB 3: DETAILED MATCHED PAIRS
    with tab3:
        render_html("<h3 class='section-heading'>Matched Pairs &amp; Human Review Queue</h3>")
        render_html(
            f"<p class='section-desc'>Review auto-confirmed duplicates (Hybrid Score &ge; {threshold:.2f}) separately from critical-difference alerts and candidate-review recommendations. Severity bands: EXACT DUPLICATE: identical text; CRITICAL: &ge; 0.90; MODERATE: 0.80&ndash;0.89; LOW: &lt; 0.80.</p>"
        )
        render_html(f"""
        <div class="status-legend-bar">
            <span class="status-pill"><span class="status-swatch" style="background:#16845B;"></span> Confirmed Duplicate ({len(detailed_pairs)})</span>
            <span class="status-pill"><span class="status-swatch" style="background:#C24141;"></span> Critical Difference ({len(blocked_review_pairs)})</span>
            <span class="status-pill"><span class="status-swatch" style="background:#B7791F;"></span> Candidate Review &mdash; Not Auto-Grouped ({len(candidate_review_pairs)})</span>
        </div>
        """)
        
        max_displayed_matches = 100
        max_displayed_alerts = 50
        def _resolve_pair_details(pair_i, pair_j):
            cached = pair_analyses.get((pair_i, pair_j))
            if cached is not None:
                return cached
            raw_sem = float(raw_similarity_matrix[pair_i][pair_j])
            if clean_text(original_data[pair_i]) == clean_text(original_data[pair_j]):
                return {
                    "semantic_score": raw_sem,
                    "detected_signals": [],
                    "risk_flags": [],
                    "human_review_recommended": False,
                }
            res = analyze_pair(original_data[pair_i], original_data[pair_j], raw_sem)
            return {
                "semantic_score": float(res.semantic_score),
                "detected_signals": list(res.detected_signals),
                "risk_flags": list(res.risk_flags),
                "human_review_recommended": bool(res.human_review_recommended),
            }

        if not detailed_pairs and not blocked_review_pairs and not candidate_review_pairs:
            st.info("No connections detected.")
        else:
            if not detailed_pairs and (blocked_review_pairs or candidate_review_pairs):
                st.info("No pairs met the confirmed hybrid match cutoff, but flagged alerts or candidate-review pairs appear below for human review.")
            for idx, (i, j, score) in enumerate(detailed_pairs[:max_displayed_matches]):
                # Compute overlapping lexical tokens
                words1 = set(cleaned_data[i].split())
                words2 = set(cleaned_data[j].split())
                common_tokens = sorted(words1.intersection(words2))
                common_str = ", ".join(common_tokens) if common_tokens else "None (Pure Semantic Match)"
                
                badge_style, level_text = classify_match_severity(
                    score,
                    is_exact_duplicate=(original_data[i] == original_data[j]),
                )
                analysis = _resolve_pair_details(i, j)
                sem_score = analysis.get("semantic_score", float(raw_similarity_matrix[i][j]))
                detected_signals = analysis.get("detected_signals", [])
                risk_flags = analysis.get("risk_flags", [])
                human_review = analysis.get("human_review_recommended", False)
                    
                render_html(
                    build_match_card_html(
                        match_number=idx + 1,
                        badge_style=badge_style,
                        level_text=level_text,
                        score=score,
                        record_a=original_data[i],
                        record_b=original_data[j],
                        common_terms=common_str,
                        pos_a=record_indices[i] + 1,
                        pos_b=record_indices[j] + 1,
                        semantic_score=sem_score,
                        detected_signals=detected_signals,
                        risk_flags=risk_flags,
                        human_review_recommended=human_review,
                    )
                )
            if len(detailed_pairs) > max_displayed_matches:
                st.info(
                    f"Showing first {max_displayed_matches} of {len(detailed_pairs)} matching pairs. KPI totals reflect all {len(detailed_pairs)} matches."
                )

            if blocked_review_pairs:
                render_html(
                    "<h4 style='color:#C24141; margin-top:1.5rem; margin-bottom:0.25rem; font-weight:600;'>"
                    "Critical Difference Alerts (Blocked from Grouping)</h4>"
                )
                render_html(
                    f"<p class='section-desc'>"
                    f"Pairs with Semantic Similarity &ge; {threshold:.2f} that were prevented from automatic duplicate grouping because critical factual, entity, numeric, or polarity differences were detected.</p>"
                )
                for alert_idx, item in enumerate(blocked_review_pairs[:max_displayed_alerts]):
                    i = item["i"]
                    j = item["j"]
                    words1 = set(cleaned_data[i].split())
                    words2 = set(cleaned_data[j].split())
                    common_tokens = sorted(words1.intersection(words2))
                    common_str = ", ".join(common_tokens) if common_tokens else "None (Pure Semantic Match)"
                    analysis = item.get("analysis") or _resolve_pair_details(i, j)
                    render_html(
                        build_match_card_html(
                            match_number=alert_idx + 1,
                            badge_style="badge-danger",
                            level_text="CRITICAL DIFFERENCE",
                            score=item["hybrid_score"],
                            record_a=original_data[i],
                            record_b=original_data[j],
                            common_terms=common_str,
                            pos_a=record_indices[i] + 1,
                            pos_b=record_indices[j] + 1,
                            semantic_score=item["semantic_score"],
                            detected_signals=analysis.get("detected_signals", []),
                            risk_flags=analysis.get("risk_flags", []),
                            human_review_recommended=True,
                            card_prefix="Review Alert",
                        )
                    )
                if len(blocked_review_pairs) > max_displayed_alerts:
                    st.info(
                        f"Showing top {max_displayed_alerts} of {len(blocked_review_pairs)} critical-difference alerts sorted by semantic similarity."
                    )

            if candidate_review_pairs:
                render_html(
                    "<h4 style='color:#B7791F; margin-top:1.5rem; margin-bottom:0.25rem; font-weight:600;'>"
                    "Potential Semantic Matches (Candidate Review &mdash; Not Auto-Grouped)</h4>"
                )
                render_html(
                    f"<p class='section-desc'>"
                    f"Borderline or cross-lingual pairs below the confirmed match cutoff ({threshold:.2f}) with zero critical differences detected. Surfaced for human review only and excluded from duplicate clusters and KPI totals.</p>"
                )
                for cand_idx, item in enumerate(candidate_review_pairs[:max_displayed_alerts]):
                    i = item["i"]
                    j = item["j"]
                    words1 = set(cleaned_data[i].split())
                    words2 = set(cleaned_data[j].split())
                    common_tokens = sorted(words1.intersection(words2))
                    common_str = ", ".join(common_tokens) if common_tokens else "None (Pure Semantic Match)"
                    analysis = item.get("analysis") or _resolve_pair_details(i, j)
                    render_html(
                        build_match_card_html(
                            match_number=cand_idx + 1,
                            badge_style="badge-review",
                            level_text="CANDIDATE REVIEW",
                            score=item["hybrid_score"],
                            record_a=original_data[i],
                            record_b=original_data[j],
                            common_terms=common_str,
                            pos_a=record_indices[i] + 1,
                            pos_b=record_indices[j] + 1,
                            semantic_score=item["semantic_score"],
                            detected_signals=analysis.get("detected_signals", []),
                            risk_flags=analysis.get("risk_flags", []),
                            human_review_recommended=True,
                            card_prefix="Candidate Review",
                            review_reason_text=item.get("reason") or None,
                        )
                    )
                if len(candidate_review_pairs) > max_displayed_alerts:
                    st.info(
                        f"Showing top {max_displayed_alerts} of {len(candidate_review_pairs)} candidate-review pairs sorted by hybrid score."
                    )

    # TAB 4: COSINE MATRIX HEATMAP
    with tab4:
        render_html("<h3 class='section-heading'>Raw Cosine Similarity Matrix</h3>")
        render_html("<p class='section-desc'>Pairwise semantic cosine similarity scores computed across all cleaned input records prior to hybrid conflict adjustments.</p>")

        matrix_labels = [
            f"Item {record_indices[idx] + 1} ({text[:25]}...)"
            if len(text) > 25
            else f"Item {record_indices[idx] + 1} ({text})"
            for idx, text in enumerate(original_data)
        ]
        df_matrix = pd.DataFrame(raw_similarity_matrix, columns=matrix_labels, index=matrix_labels)

        # Display the formatted dataframe
        st.dataframe(df_matrix, use_container_width=True)
        st.caption(f"Matrix dimensions: {len(original_data)} x {len(original_data)} records.")

else:
    # Render enterprise header
    render_hero_header()

    # 12. INITIAL WELCOME CANVAS
    welcome_cols = st.columns([1.1, 0.9], gap="large")

    with welcome_cols[0]:
        render_html("""
        <div class="welcome-section">
            <h3 class="welcome-heading">How DupDetector AI Works</h3>
            <p class="welcome-desc">
                Select an input source in the sidebar, review the similarity threshold, and run analysis to identify exact duplicates, semantic paraphrases, and records requiring human verification.
            </p>
            <div class="architecture-diagram-container">
                <svg viewBox="0 0 580 180" width="100%" height="auto" style="display: block;">
                    <path d="M 105 90 L 145 90" stroke="#CBD5E1" stroke-width="2" fill="none"/>
                    <path d="M 245 90 L 285 90" stroke="#CBD5E1" stroke-width="2" fill="none"/>
                    <path d="M 385 90 L 425 90" stroke="#CBD5E1" stroke-width="2" fill="none"/>

                    <rect x="10" y="50" width="95" height="80" rx="10" fill="#FFFFFF" stroke="#E5E9F0" stroke-width="1.5"/>
                    <text x="57" y="84" text-anchor="middle" fill="#172033" font-size="11" font-weight="600" font-family="Inter, sans-serif">1. Ingest</text>
                    <text x="57" y="104" text-anchor="middle" fill="#64748B" font-size="9" font-family="Inter, sans-serif">Manual / CSV / PDF</text>

                    <rect x="145" y="50" width="100" height="80" rx="10" fill="#FFFFFF" stroke="#E5E9F0" stroke-width="1.5"/>
                    <text x="195" y="84" text-anchor="middle" fill="#172033" font-size="11" font-weight="600" font-family="Inter, sans-serif">2. Embed</text>
                    <text x="195" y="104" text-anchor="middle" fill="#64748B" font-size="9" font-family="Inter, sans-serif">MiniLM 384d Space</text>

                    <rect x="285" y="50" width="100" height="80" rx="10" fill="#FFFFFF" stroke="#E5E9F0" stroke-width="1.5"/>
                    <text x="335" y="84" text-anchor="middle" fill="#315EAA" font-size="11" font-weight="600" font-family="Inter, sans-serif">3. Hybrid Check</text>
                    <text x="335" y="104" text-anchor="middle" fill="#64748B" font-size="9" font-family="Inter, sans-serif">Entities &amp; Conflicts</text>

                    <rect x="425" y="50" width="145" height="80" rx="10" fill="#F3F6FC" stroke="#315EAA" stroke-width="1.5"/>
                    <text x="497" y="84" text-anchor="middle" fill="#172033" font-size="11" font-weight="600" font-family="Inter, sans-serif">4. Triage Output</text>
                    <text x="497" y="104" text-anchor="middle" fill="#16845B" font-size="9" font-weight="600" font-family="Inter, sans-serif">Clusters · Graph · Review</text>
                </svg>
            </div>
            <div style="background: #F3F6FC; border: 1px solid #D5E0F2; border-radius: 8px; padding: 0.9rem 1rem; margin-top: 1.15rem;">
                <p style="color: #315EAA; font-size: 0.84rem; font-weight: 600; margin: 0 0 3px 0;">Getting Started</p>
                <p style="color: #475569; font-size: 0.82rem; margin: 0; line-height: 1.45;">
                    Click <strong>Run Duplicate Analysis</strong> in the sidebar to inspect the sample records across clusters, graph topology, and pair diagnostics.
                </p>
            </div>
        </div>
        """)

    with welcome_cols[1]:
        render_html("""
        <div class="welcome-section">
            <h3 class="welcome-heading">Core Capabilities</h3>

            <div class="welcome-feature-card">
                <div class="feature-icon">ML</div>
                <div class="feature-text">
                    <h4>Native Multilingual Semantics</h4>
                    <p>Evaluates English, Hindi, Marathi, and mixed text directly in local embedding space with optional opt-in translation.</p>
                </div>
            </div>

            <div class="welcome-feature-card">
                <div class="feature-icon">CG</div>
                <div class="feature-text">
                    <h4>Conflict &amp; Entity Protection</h4>
                    <p>Flags conflicting numbers, dates, negations, event order reversals, and distinct entity names before grouping.</p>
                </div>
            </div>

            <div class="welcome-feature-card">
                <div class="feature-icon">HR</div>
                <div class="feature-text">
                    <h4>Candidate Human Review Queue</h4>
                    <p>Separates borderline paraphrases from confirmed duplicates with explicit reasons and zero auto-grouping.</p>
                </div>
            </div>

            <div class="welcome-feature-card">
                <div class="feature-icon">NG</div>
                <div class="feature-text">
                    <h4>Scalable Network &amp; Matrix Views</h4>
                    <p>Visualizes high-priority clusters with responsive node/edge caps while computing KPIs over the full dataset.</p>
                </div>
            </div>
        </div>
        """)