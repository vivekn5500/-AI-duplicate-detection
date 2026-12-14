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
        padding-top: 0.9rem !important;
        padding-bottom: 2rem !important;
        max-width: 1280px !important;
    }

    /* Hide Default Streamlit Chrome cleanly without extra top void */
    header[data-testid="stHeader"] {
        display: none !important;
    }
    footer {
        visibility: hidden !important;
    }
    div[data-testid="stDecoration"] {
        display: none !important;
    }

    /* Sidebar Surface, Scrolling & Hierarchy */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E5E9F0 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
        padding: 1rem 1rem 0.75rem 1rem !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label {
        color: #172033 !important;
    }

    section[data-testid="stSidebar"] .brand-sidebar {
        padding: 0 0 0.75rem 0;
        border-bottom: 1px solid #E5E9F0;
        margin-bottom: 0.85rem;
    }

    .sidebar-section-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569;
        margin: 0.25rem 0 0.45rem 0;
    }

    .sidebar-settings-divider {
        border-top: 1px solid #E5E9F0;
        margin: 0.95rem 0 0.75rem 0;
        padding-top: 0.8rem;
    }

    /* Keep Primary Action Button consistently visible in sidebar footer */
    section[data-testid="stSidebar"] div.stElementContainer:has(button[kind="primary"]),
    section[data-testid="stSidebar"] div[data-testid="element-container"]:has(button[kind="primary"]) {
        position: sticky !important;
        bottom: 0 !important;
        z-index: 20 !important;
        background-color: #FFFFFF !important;
        border-top: 1px solid #E5E9F0 !important;
        padding: 0.7rem 0 0.4rem 0 !important;
        margin-top: 0.6rem !important;
    }

    /* Input Source Selector Cards */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label > div:first-child {
        display: none !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 7px !important;
        padding: 2px 0 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label {
        background: #FFFFFF !important;
        border: 1px solid #E5E9F0 !important;
        border-radius: 8px !important;
        padding: 9px 12px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: border-color 0.2s ease, background-color 0.2s ease !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        width: 100% !important;
        position: relative;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
        border-color: #315EAA !important;
        background: #F8FAFC !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:has(input[type="radio"]:checked) {
        border-color: #315EAA !important;
        background: #F3F6FC !important;
        box-shadow: inset 0 0 0 1px rgba(49, 94, 170, 0.22) !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:has(input[type="radio"]:checked)::before {
        content: "";
        position: absolute;
        top: 12px;
        right: 12px;
        width: 7px;
        height: 7px;
        background-color: #315EAA;
        border-radius: 50%;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(1)::after {
        content: "Paste or edit lines directly.";
        font-size: 0.76rem !important;
        color: #475569 !important;
        margin-top: 2px !important;
        font-weight: 400 !important;
        line-height: 1.35 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(2)::after {
        content: "Batch read rows from first CSV column.";
        font-size: 0.76rem !important;
        color: #475569 !important;
        margin-top: 2px !important;
        font-weight: 400 !important;
        line-height: 1.35 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(3)::after {
        content: "Extract text lines across PDF pages.";
        font-size: 0.76rem !important;
        color: #475569 !important;
        margin-top: 2px !important;
        font-weight: 400 !important;
        line-height: 1.35 !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label [data-testid="stMarkdownContainer"] p {
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
        margin: 0 !important;
    }

    .input-card-header {
        margin: 0.75rem 0 0.4rem 0;
    }
    .input-card-header h4 {
        margin: 0 0 2px 0 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
    }
    .input-card-header p {
        margin: 0 !important;
        font-size: 0.78rem !important;
        color: #475569 !important;
        line-height: 1.4 !important;
    }
    .input-meta-pill {
        display: inline-block;
        margin-top: 4px;
        padding: 3px 9px;
        border-radius: 6px;
        background: #F1F5F9;
        border: 1px solid #E5E9F0;
        color: #172033;
        font-size: 0.74rem;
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
        padding: 10px 12px !important;
        line-height: 1.5 !important;
        min-height: 160px !important;
        resize: vertical !important;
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
        border-radius: 10px;
        padding: 1.05rem 1.35rem;
        margin-bottom: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1.1rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }

    .hero-content {
        flex: 1 1 300px;
        min-width: 260px;
    }

    .hero-logo-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 5px;
    }

    .hero-badge {
        background: #EEF2FA;
        border: 1px solid #D5E0F2;
        color: #315EAA;
        font-size: 0.68rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .hero-status {
        color: #16845B;
        font-size: 0.74rem;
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
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        margin: 0 0 3px 0 !important;
        letter-spacing: -0.02em !important;
        line-height: 1.2 !important;
        color: #172033 !important;
    }

    .hero-title .highlight {
        color: #315EAA !important;
    }

    .hero-subtitle {
        font-size: 0.88rem !important;
        color: #475569 !important;
        margin: 0 !important;
        font-weight: 400 !important;
        line-height: 1.45 !important;
    }

    .hero-stats {
        flex: 0 1 auto;
        display: grid;
        grid-template-columns: repeat(3, minmax(112px, auto));
        gap: 0.6rem;
        align-items: stretch;
    }

    .spec-card {
        background: #F7F8FA !important;
        border: 1px solid #E5E9F0 !important;
        padding: 9px 13px !important;
        border-radius: 8px !important;
        text-align: left !important;
    }

    .spec-value {
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
        margin-bottom: 2px !important;
        white-space: nowrap !important;
        line-height: 1.25 !important;
    }

    .spec-label {
        font-size: 0.68rem !important;
        color: #64748B !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        white-space: nowrap !important;
        line-height: 1.2 !important;
    }

    @media (max-width: 1120px) {
        .hero-stats {
            width: 100%;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        }
        .spec-value,
        .spec-label {
            white-space: normal !important;
        }
    }

    /* Welcome / Empty State Layout */
    .welcome-section {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }
    .welcome-heading {
        color: #172033 !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        margin-top: 0 !important;
        margin-bottom: 0.45rem !important;
        letter-spacing: -0.01em !important;
    }
    .welcome-desc {
        color: #475569;
        font-size: 0.86rem;
        line-height: 1.5;
        margin-bottom: 1rem;
    }
    .architecture-diagram-container {
        background: #F7F8FA;
        border: 1px solid #E5E9F0;
        border-radius: 8px;
        padding: 0.85rem 0.9rem;
        display: flex;
        justify-content: center;
        align-items: center;
    }
    .welcome-quick-facts {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.6rem;
        margin-top: 0.85rem;
    }
    .quick-fact-item {
        background: #F7F8FA;
        border: 1px solid #E5E9F0;
        border-radius: 8px;
        padding: 0.6rem 0.75rem;
    }
    .quick-fact-label {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 2px;
    }
    .quick-fact-value {
        font-size: 0.8rem;
        font-weight: 600;
        color: #172033;
    }
    @media (max-width: 960px) {
        .welcome-quick-facts {
            grid-template-columns: 1fr;
        }
    }
    .welcome-feature-card {
        display: flex;
        gap: 0.8rem;
        align-items: flex-start;
        background: #F7F8FA;
        border: 1px solid #E5E9F0;
        border-radius: 8px;
        padding: 0.72rem 0.88rem;
        margin-bottom: 0.58rem;
    }
    .welcome-feature-card:last-child {
        margin-bottom: 0;
    }
    .feature-icon {
        font-size: 0.75rem;
        background: #EEF2FA;
        color: #315EAA;
        border-radius: 6px;
        width: 34px;
        height: 34px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid #D5E0F2;
        flex-shrink: 0;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .feature-text {
        flex: 1;
    }
    .feature-text h4 {
        color: #172033 !important;
        margin: 0 0 2px 0 !important;
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        line-height: 1.3 !important;
    }
    .feature-text p {
        color: #475569;
        margin: 0 !important;
        font-size: 0.79rem !important;
        line-height: 1.42 !important;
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
        color: #475569;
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
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }
    .group-title {
        font-size: 1rem;
        font-weight: 600;
        color: #172033;
        padding-bottom: 0.55rem;
        margin-bottom: 0.55rem;
        border-bottom: 1px solid #F1F5F9;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .group-title-main {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
    }
    .group-count-pill {
        font-size: 0.75rem;
        font-weight: 600;
        color: #315EAA;
        background: #EEF2FA;
        border: 1px solid #D5E0F2;
        padding: 2px 9px;
        border-radius: 6px;
    }
    .group-item {
        font-size: 0.9rem;
        color: #172033;
        padding: 0.52rem 0;
        border-bottom: 1px solid #F1F5F9;
        line-height: 1.55;
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.75rem;
        flex-wrap: wrap;
    }
    .group-item:last-of-type {
        border-bottom: none;
    }
    .group-record-text {
        flex: 1 1 300px;
    }
    .group-record-pos {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 500;
        white-space: nowrap;
    }

    /* Keyword Badges (Visually Secondary) */
    .badge-container {
        margin-top: 0.65rem;
        padding-top: 0.5rem;
        border-top: 1px dashed #E5E9F0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
    }
    .keyword-prefix {
        font-size: 0.72rem;
        font-weight: 600;
        color: #64748B;
        margin-right: 0.2rem;
    }
    .keyword-badge {
        display: inline-block;
        background: #F8FAFC;
        color: #64748B;
        border: 1px solid #E5E9F0;
        padding: 0.16rem 0.55rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 500;
    }

    /* Match & Review Cards */
    .match-card {
        background: #FFFFFF;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(23, 32, 51, 0.04);
    }
    .match-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 0.75rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .match-text-container {
        font-size: 0.9rem;
        color: #172033;
        line-height: 1.55;
    }
    .match-records-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.7rem;
    }
    .match-record-pane {
        background: #F8FAFC;
        border: 1px solid #E5E9F0;
        border-radius: 8px;
        padding: 0.6rem 0.78rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #172033;
    }
    @media (max-width: 860px) {
        .match-records-grid {
            grid-template-columns: 1fr;
        }
    }
    .strength-pill {
        font-size: 0.72rem;
        font-weight: 600;
        color: #475569;
        background: #F1F5F9;
        border: 1px solid #E5E9F0;
        padding: 3px 8px;
        border-radius: 6px;
    }
    .candidate-callout {
        margin-top: 0.55rem;
        background: #FEF7EC;
        border: 1px solid #F3D9B1;
        border-left: 3px solid #B7791F;
        border-radius: 6px;
        padding: 0.45rem 0.72rem;
        font-size: 0.82rem;
        line-height: 1.45;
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
        background: #EEF2FA;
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
        label_text, safe_title = build_graph_node_attrs(data[i], max_label_length=48)
        G.add_node(i, label=label_text, title=safe_title)

    for i, j, score in selection.selected_edges:
        G.add_edge(i, j, weight=float(round(score, 2)), title=f"Cosine Similarity: {score:.2f}")

    # Light enterprise canvas matching application surface
    net = Network(
        height=f"{height}px",
        width="100%",
        bgcolor="#F7F8FA",
        font_color="#172033",
        cdn_resources="in_line",
    )
    net.from_nx(G)

    large_graph = selection.shown_nodes > 40 or selection.shown_edges > 60
    edge_smooth = {"enabled": False} if large_graph else {"enabled": True, "type": "dynamic"}

    options = {
        "nodes": {
            "borderWidth": 2,
            "borderWidthSelected": 3,
            "color": {
                "border": "#315EAA",
                "background": "#EEF2FA",
                "highlight": {
                    "border": "#16845B",
                    "background": "#ECFDF5"
                },
                "hover": {
                    "border": "#274D8C",
                    "background": "#DDE7F7"
                }
            },
            "font": {
                "color": "#172033",
                "size": 13,
                "face": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
                "background": "rgba(255, 255, 255, 0.90)",
                "strokeWidth": 0
            },
            "shape": "dot",
            "size": 18
        },
        "edges": {
            "width": 1.8,
            "color": {
                "color": "rgba(49, 94, 170, 0.45)",
                "highlight": "#16845B",
                "hover": "#315EAA",
                "inherit": False
            },
            "smooth": edge_smooth,
        },
        "interaction": {
            "hover": True,
            "tooltipDelay": 100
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
            <h2 style='margin:0; font-weight:700; color:#172033; font-size:1.25rem; letter-spacing:-0.02em;'>DupDetector <span style="color:#315EAA;">AI</span></h2>
        </div>
        <p style='margin:3px 0 0 0; color:#475569; font-size:0.74rem; font-weight:500;'>Semantic Deduplication &amp; Review</p>
    </div>
    <div class="sidebar-section-label">1. Data Input</div>
    """)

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
            <p>One record per line; blank lines are ignored.</p>
        </div>
        """)
        user_input = st.text_area(
            "Records Input",
            value="The weather is very sunny and warm today.\nIt is extremely bright, sunny, and warm outside.\nMachine learning models require a lot of computational power.\nTraining neural networks is computationally expensive.\nEl clima está muy soleado hoy.\nDesigning databases requires normal form scaling.",
            height=170,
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
            <p>Upload a UTF-8 .csv file; the first column is parsed per row.</p>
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
            <p>Upload a searchable .pdf document; text lines are extracted across pages.</p>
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

    render_html("""
    <div class="sidebar-settings-divider">
        <div class="sidebar-section-label" style="margin-top:0;">2. Analysis Settings</div>
    </div>
    """)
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
        "Local-only when unchecked. If enabled, non-English lines may be sent to Google Translate; avoid confidential data."
    )

    run_pipeline = st.button("Run Duplicate Analysis", type="primary", use_container_width=True)

# 7. HEADER RENDER ENGINE
def render_hero_header(stats_html=None):
    if stats_html is None:
        stats_html = """
        <div class="spec-card" style="border-top: 3px solid #315EAA !important;">
            <div class="spec-value">MiniLM-L12</div>
            <div class="spec-label">Embedding Model</div>
        </div>
        <div class="spec-card" style="border-top: 3px solid #16845B !important;">
            <div class="spec-value">Hybrid + Entity</div>
            <div class="spec-label">Conflict Guard</div>
        </div>
        <div class="spec-card" style="border-top: 3px solid #B7791F !important;">
            <div class="spec-value">EN / HI / MR</div>
            <div class="spec-label">Languages</div>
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

    # Compile analysis context metadata for the header (avoiding repeating KPI counts below)
    stats_html = f"""
    <div class="spec-card" style="border-top: 3px solid #315EAA !important;">
        <div class="spec-value">{threshold:.2f}</div>
        <div class="spec-label">Active Cutoff</div>
    </div>
    <div class="spec-card" style="border-top: 3px solid #16845B !important;">
        <div class="spec-value">MiniLM-L12</div>
        <div class="spec-label">Embedding Model</div>
    </div>
    <div class="spec-card" style="border-top: 3px solid #315EAA !important;">
        <div class="spec-value">Hybrid + Entity</div>
        <div class="spec-label">Conflict Guard</div>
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
            <div class="kpi-subtext">Cleaned records analyzed</div>
        </div>
        <div class="kpi-card kpi-card-amber">
            <div class="kpi-value">{total_matches}</div>
            <div class="kpi-label">Similar Matches (&ge; {threshold:.2f})</div>
            <div class="kpi-subtext">Confirmed duplicate pairs</div>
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
            <div class="legend-item"><span class="legend-dot"></span> Record Node (hover for full text)</div>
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
            f"<p class='section-desc'>Confirmed Duplicate pairs meet the hybrid cutoff (&ge; {threshold:.2f}) with zero blocking conflicts. Similarity strength bands (Exact Match, High &ge; 0.90, Moderate 0.80&ndash;0.89, Low &lt; 0.80) describe score magnitude separately from conflict alerts.</p>"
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
        _strength_display_map = {
            "EXACT DUPLICATE": "Exact Match",
            "CRITICAL": "Strength: High",
            "MODERATE": "Strength: Moderate",
            "LOW": "Strength: Low",
        }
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
                
                _, raw_band = classify_match_severity(
                    score,
                    is_exact_duplicate=(original_data[i] == original_data[j]),
                )
                strength_label = _strength_display_map.get(raw_band, "Strength: Confirmed")
                analysis = _resolve_pair_details(i, j)
                sem_score = analysis.get("semantic_score", float(raw_similarity_matrix[i][j]))
                detected_signals = analysis.get("detected_signals", [])
                risk_flags = analysis.get("risk_flags", [])
                human_review = analysis.get("human_review_recommended", False)
                review_status_text = (
                    f"Optional spot-check (confirmed >= {threshold:.2f}, below 0.85 high-confidence band)"
                    if human_review and not detected_signals
                    else None
                )
                    
                render_html(
                    build_match_card_html(
                        match_number=idx + 1,
                        badge_style="badge-high",
                        level_text="CONFIRMED DUPLICATE",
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
                        strength_label=strength_label,
                        review_status_text=review_status_text,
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
                            strength_label=f"Semantic: {float(item['semantic_score']):.2f}",
                            side_by_side=True,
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
                    f"Borderline or cross-lingual pairs strictly below the confirmed match cutoff ({threshold:.2f}) with zero critical differences detected. Surfaced for human verification only and excluded from duplicate clusters and KPI totals.</p>"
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
                            strength_label="Not Auto-Grouped",
                            threshold=threshold,
                            is_subthreshold=True,
                            side_by_side=True,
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

        normalized_matrix_texts = [" ".join(text.split()) for text in original_data]
        matrix_labels = [
            f"Item {record_indices[idx] + 1} ({norm_text[:28]}...)"
            if len(norm_text) > 28
            else f"Item {record_indices[idx] + 1} ({norm_text})"
            for idx, norm_text in enumerate(normalized_matrix_texts)
        ]
        df_matrix = pd.DataFrame(raw_similarity_matrix, columns=matrix_labels, index=matrix_labels)
        matrix_column_config = {
            col_label: st.column_config.NumberColumn(
                col_label,
                format="%.3f",
                width="small",
            )
            for col_label in matrix_labels
        }
        matrix_height = min(480, max(220, 42 + 35 * len(original_data)))

        # Display formatted numeric columns while preserving exact float values
        st.dataframe(
            df_matrix,
            use_container_width=True,
            height=matrix_height,
            column_config=matrix_column_config,
        )
        truncated_count = sum(1 for t in normalized_matrix_texts if len(t) > 28)
        caption_parts = [f"Matrix dimensions: {len(original_data)} x {len(original_data)} records (3-decimal display formatting; full floating-point precision preserved)."]
        if truncated_count:
            caption_parts.append(f"{truncated_count} long label(s) abbreviated in headers — see Tabs 1 and 3 for full record text.")
        st.caption(" ".join(caption_parts))

else:
    # Render enterprise header
    render_hero_header()

    # 12. INITIAL WELCOME CANVAS
    welcome_cols = st.columns([1.08, 0.92], gap="medium")

    with welcome_cols[0]:
        render_html("""
        <div class="welcome-section">
            <h3 class="welcome-heading">How DupDetector AI Works</h3>
            <p class="welcome-desc">
                Select an input source in the sidebar, set the similarity cutoff, and run analysis to surface confirmed duplicates, critical-conflict blocks, and human-review pairs.
            </p>
            <div class="architecture-diagram-container">
                <svg viewBox="0 0 600 104" width="100%" height="auto" style="display: block;">
                    <defs>
                        <marker id="flow-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                            <path d="M0,0 L6,3 L0,6 Z" fill="#94A3B8"/>
                        </marker>
                    </defs>
                    <path d="M 122 52 L 150 52" stroke="#94A3B8" stroke-width="1.75" fill="none" marker-end="url(#flow-arrow)"/>
                    <path d="M 274 52 L 302 52" stroke="#94A3B8" stroke-width="1.75" fill="none" marker-end="url(#flow-arrow)"/>
                    <path d="M 426 52 L 454 52" stroke="#94A3B8" stroke-width="1.75" fill="none" marker-end="url(#flow-arrow)"/>

                    <rect x="4" y="10" width="118" height="84" rx="8" fill="#FFFFFF" stroke="#E5E9F0" stroke-width="1.5"/>
                    <text x="63" y="44" text-anchor="middle" fill="#172033" font-size="13" font-weight="600" font-family="Inter, sans-serif">1. Ingest</text>
                    <text x="63" y="65" text-anchor="middle" fill="#475569" font-size="10.5" font-family="Inter, sans-serif">Manual / CSV / PDF</text>

                    <rect x="156" y="10" width="118" height="84" rx="8" fill="#FFFFFF" stroke="#E5E9F0" stroke-width="1.5"/>
                    <text x="215" y="44" text-anchor="middle" fill="#172033" font-size="13" font-weight="600" font-family="Inter, sans-serif">2. Embed</text>
                    <text x="215" y="65" text-anchor="middle" fill="#475569" font-size="10.5" font-family="Inter, sans-serif">MiniLM 384-D Space</text>

                    <rect x="308" y="10" width="118" height="84" rx="8" fill="#FFFFFF" stroke="#315EAA" stroke-width="1.5"/>
                    <text x="367" y="44" text-anchor="middle" fill="#315EAA" font-size="13" font-weight="600" font-family="Inter, sans-serif">3. Hybrid</text>
                    <text x="367" y="65" text-anchor="middle" fill="#475569" font-size="10.5" font-family="Inter, sans-serif">Entities &amp; Conflicts</text>

                    <rect x="460" y="10" width="136" height="84" rx="8" fill="#F3F6FC" stroke="#315EAA" stroke-width="1.5"/>
                    <text x="528" y="44" text-anchor="middle" fill="#172033" font-size="13" font-weight="600" font-family="Inter, sans-serif">4. Triage</text>
                    <text x="528" y="65" text-anchor="middle" fill="#16845B" font-size="10.5" font-weight="600" font-family="Inter, sans-serif">Clusters &amp; Review</text>
                </svg>
            </div>
            <div class="welcome-quick-facts">
                <div class="quick-fact-item">
                    <div class="quick-fact-label">Input Sources</div>
                    <div class="quick-fact-value">Manual, CSV, PDF</div>
                </div>
                <div class="quick-fact-item">
                    <div class="quick-fact-label">Default Cutoff</div>
                    <div class="quick-fact-value">0.75 Hybrid Score</div>
                </div>
                <div class="quick-fact-item">
                    <div class="quick-fact-label">Data Handling</div>
                    <div class="quick-fact-value">Local by Default</div>
                </div>
            </div>
            <div style="background: #F3F6FC; border: 1px solid #D5E0F2; border-radius: 8px; padding: 0.78rem 0.95rem; margin-top: 0.85rem;">
                <p style="color: #315EAA; font-size: 0.82rem; font-weight: 600; margin: 0 0 2px 0;">Getting Started</p>
                <p style="color: #475569; font-size: 0.8rem; margin: 0; line-height: 1.45;">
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
                    <p>Evaluates English, Hindi, Marathi, and mixed text in local vector space with optional opt-in translation.</p>
                </div>
            </div>

            <div class="welcome-feature-card">
                <div class="feature-icon">CG</div>
                <div class="feature-text">
                    <h4>Conflict &amp; Entity Protection</h4>
                    <p>Blocks mismatched numbers, dates, negations, event order reversals, and distinct entity names before grouping.</p>
                </div>
            </div>

            <div class="welcome-feature-card">
                <div class="feature-icon">HR</div>
                <div class="feature-text">
                    <h4>Candidate Human Review Queue</h4>
                    <p>Separates borderline paraphrases from confirmed duplicates with explicit review reasons and zero auto-grouping.</p>
                </div>
            </div>

            <div class="welcome-feature-card">
                <div class="feature-icon">NG</div>
                <div class="feature-text">
                    <h4>Scalable Network &amp; Matrix Views</h4>
                    <p>Renders high-priority cluster graphs under strict node/edge caps while computing KPIs over all records.</p>
                </div>
            </div>
        </div>
        """)