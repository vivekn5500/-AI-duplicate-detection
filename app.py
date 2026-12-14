import html
import json
import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yake
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity

from export_utils import (
    build_analysis_summary_report,
    build_critical_differences_report,
    build_duplicate_records_report,
    build_potential_matches_report,
    dataframe_to_csv_bytes,
)
from graph_utils import MAX_GRAPH_EDGES, MAX_GRAPH_NODES, select_graph_subgraph
from html_utils import (
    build_cluster_card_html,
    build_graph_node_attrs,
    build_match_card_html,
    clean_html_for_markdown,
)
from hybrid_matching import analyze_pair
from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer
from pipeline_utils import run_analysis_pipeline, PipelineExecutionError, classify_match_severity, compute_connected_clusters, extract_conflict_review_pairs, extract_semantic_candidate_review_pairs, extract_threshold_pairs, validate_records_for_analysis
from text_utils import clean_text
from translation_utils import STATUS_SKIPPED_DISABLED, translate_records
from upload_utils import (
    MAX_PDF_PAGES,
    MAX_RECORDS,
    MAX_UPLOAD_SIZE_BYTES,
    UploadValidationError,
    parse_csv_bytes,
    parse_manual_records,
    parse_pdf_bytes,
    read_uploaded_file_bytes,
)

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="DupDetector AI | Document & Data Deduplication",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. CACHED AI RESOURCES (Lazy-loaded on analysis execution; failures are not cached)
@st.cache_resource
def load_transformer_model():
    return load_sentence_transformer(DEFAULT_MODEL_NAME)


@st.cache_resource
def _get_yake_extractor():
    return yake.KeywordExtractor(lan="en", top=3)


_DEFAULT_SAMPLE_RECORDS = (
    "The weather is very sunny and warm today.\n"
    "It is extremely bright, sunny, and warm outside.\n"
    "Machine learning models require a lot of computational power.\n"
    "Training neural networks is computationally expensive.\n"
    "El clima está muy soleado hoy.\n"
    "Designing databases requires normal form scaling."
)

_PAGES_MAIN = ["Find Duplicates", "Analysis Results", "Downloads"]
_PAGES_ADVANCED = [
    "Advanced Analysis",
    "Similarity Network Graph",
    "Cosine Similarity Matrix",
    "Advanced Settings",
]
_PAGES_INFO = ["How It Works", "About DupDetector AI"]


def clear_analysis_state():
    """Reset computed analysis state so failed runs do not display stale results."""
    st.session_state["embeddings"] = None
    st.session_state["similarity_matrix"] = None
    st.session_state["hybrid_matrix"] = None
    st.session_state["pair_analyses"] = {}
    st.session_state["cleaned_data"] = None
    st.session_state["original_data"] = None
    st.session_state["record_indices"] = None
    st.session_state["keywords"] = {}
    st.session_state["translation_summary"] = None
    st.session_state["_cached_graph_key"] = None
    st.session_state["_cached_graph_html"] = None


# Initialize persistent Session State keys
_DEFAULTS = {
    "run_id": 0,
    "active_page": "Find Duplicates",
    "input_channel": "Manual Feed",
    "manual_input_text": _DEFAULT_SAMPLE_RECORDS,
    "input_source_name": "Manual Text Input",
    "threshold": 0.75,
    "allow_external_translation": False,
    "embeddings": None,
    "similarity_matrix": None,
    "hybrid_matrix": None,
    "pair_analyses": {},
    "cleaned_data": None,
    "original_data": None,
    "record_indices": None,
    "keywords": {},
    "translation_summary": None,
    "_cached_graph_key": None,
    "_cached_graph_html": None,
}
for _key, _val in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# 3. SAFE HTML RENDERING HELPER
def render_html(html_str):
    cleaned_html = clean_html_for_markdown(html_str)
    st.markdown(cleaned_html, unsafe_allow_html=True)


# 4. DESIGN SYSTEM CSS (Dark Navy Navigation + Warm Ivory Workspace)
st.markdown("""
<style>
    html, body, [class*="css"], div[class*="st-"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }

    .stApp {
        background-color: #F8F7F4 !important;
        color: #172033 !important;
    }

    .block-container {
        padding-top: 1.15rem !important;
        padding-bottom: 2.25rem !important;
        max-width: 1220px !important;
    }

    header[data-testid="stHeader"] {
        display: none !important;
    }
    footer {
        visibility: hidden !important;
    }
    div[data-testid="stDecoration"] {
        display: none !important;
    }

    /* Dark Navy Sidebar Navigation */
    section[data-testid="stSidebar"] {
        background-color: #0F1B33 !important;
        border-right: 1px solid #1E2E4D !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
        padding: 1.1rem 0.95rem 1.25rem 0.95rem !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label {
        color: #E2E8F0 !important;
    }

    .nav-brand {
        padding: 0 0.25rem 0.95rem 0.25rem;
        border-bottom: 1px solid #1E2E4D;
        margin-bottom: 0.95rem;
    }
    .nav-brand-row {
        display: flex;
        align-items: center;
        gap: 9px;
    }
    .nav-brand-badge {
        width: 10px;
        height: 10px;
        border-radius: 3px;
        background-color: #60A5FA;
        display: inline-block;
        flex-shrink: 0;
    }
    .nav-brand-title {
        margin: 0;
        font-size: 1.2rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .nav-brand-title span {
        color: #93C5FD;
    }
    .nav-brand-sub {
        margin: 3px 0 0 0;
        font-size: 0.76rem;
        color: #94A3B8;
    }

    .nav-group-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: #8BA2C4;
        padding: 0 0.45rem;
        margin: 0.95rem 0 0.35rem 0;
    }

    section[data-testid="stSidebar"] div.stButton > button {
        width: 100% !important;
        justify-content: flex-start !important;
        text-align: left !important;
        background-color: transparent !important;
        color: #CBD5E1 !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        padding: 0.5rem 0.7rem !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        margin-bottom: 2px !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease, color 0.15s ease !important;
    }
    section[data-testid="stSidebar"] div.stButton > button:hover {
        background-color: #1A2B4C !important;
        color: #FFFFFF !important;
        border-color: #29416E !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background-color: #1E3A6D !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
        border-left: 3px solid #60A5FA !important;
        font-weight: 600 !important;
    }

    .sidebar-status-box {
        margin-top: 1.15rem;
        padding: 0.75rem 0.85rem;
        background-color: #152442;
        border: 1px solid #24385E;
        border-radius: 8px;
    }
    .sidebar-status-title {
        font-size: 0.72rem;
        font-weight: 600;
        color: #93C5FD;
        margin-bottom: 3px;
    }
    .sidebar-status-text {
        font-size: 0.8rem;
        color: #E2E8F0;
        line-height: 1.4;
    }

    /* Workflow Step Bar */
    .workflow-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.55rem;
        margin-bottom: 1.1rem;
    }
    .workflow-step {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 8px;
        padding: 0.52rem 0.75rem;
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.82rem;
        color: #64748B;
        font-weight: 500;
    }
    .workflow-step-num {
        width: 20px;
        height: 20px;
        border-radius: 50%;
        background: #F1F5F9;
        color: #475569;
        font-size: 0.72rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .workflow-step-active {
        background: #EFF6FF;
        border-color: #93C5FD;
        color: #1E3A8A;
        font-weight: 600;
    }
    .workflow-step-active .workflow-step-num {
        background: #1D4ED8;
        color: #FFFFFF;
    }
    .workflow-step-done {
        background: #ECFDF5;
        border-color: #A7F3D0;
        color: #15803D;
    }
    .workflow-step-done .workflow-step-num {
        background: #15803D;
        color: #FFFFFF;
    }
    @media (max-width: 900px) {
        .workflow-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    /* Main First-Screen Hero & Upload Workspace */
    .page-hero {
        margin-bottom: 1rem;
    }
    .page-hero h1 {
        font-size: 1.95rem !important;
        font-weight: 700 !important;
        color: #172033 !important;
        letter-spacing: -0.025em !important;
        line-height: 1.2 !important;
        margin: 0 0 0.35rem 0 !important;
    }
    .page-hero p {
        font-size: 0.98rem !important;
        color: #475569 !important;
        line-height: 1.5 !important;
        margin: 0 !important;
        max-width: 780px;
    }

    .upload-workspace-banner {
        background: #FFFFFF;
        border: 1px solid #DFDDD4;
        border-top: 4px solid #1D4ED8;
        border-radius: 12px;
        padding: 1.15rem 1.35rem 0.95rem 1.35rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 27, 51, 0.04);
    }
    .upload-workspace-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #172033;
        margin: 0 0 0.25rem 0;
    }
    .upload-workspace-sub {
        font-size: 0.86rem;
        color: #475569;
        margin: 0;
    }

    /* Main Workspace Inputs & Buttons */
    div[data-testid="stAppViewContainer"] div[data-testid="stRadio"] [role="radiogroup"] {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 0.45rem 0.75rem;
        gap: 1rem;
    }
    div[data-testid="stAppViewContainer"] div[data-testid="stRadio"] [role="radiogroup"] label p {
        color: #1E3A8A !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        color: #172033 !important;
        font-size: 0.9rem !important;
        padding: 12px 14px !important;
        line-height: 1.55 !important;
        min-height: 175px !important;
    }
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #1D4ED8 !important;
        box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.14) !important;
    }

    div[data-testid="stFileUploader"] {
        background-color: #EFF6FF !important;
        border: 2px dashed #93C5FD !important;
        border-radius: 10px !important;
        padding: 18px !important;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #1D4ED8 !important;
        background-color: #E0EDFF !important;
    }

    div[data-testid="stAppViewContainer"] div.stButton > button[kind="primary"],
    div[data-testid="stDownloadButton"] > button {
        background-color: #1D4ED8 !important;
        border: 1px solid #1E40AF !important;
        border-radius: 9px !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        padding: 0.68rem 1.25rem !important;
        box-shadow: 0 1px 3px rgba(29, 78, 216, 0.2) !important;
    }
    div[data-testid="stAppViewContainer"] div.stButton > button[kind="primary"]:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        background-color: #1E3A8A !important;
        border-color: #1E3A8A !important;
    }

    div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"] {
        background-color: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        border-radius: 9px !important;
        color: #1E3A8A !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }
    div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"]:hover {
        background-color: #DBEAFE !important;
        border-color: #93C5FD !important;
    }

    /* Info Strip & Surface Cards */
    .preview-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin: 0.5rem 0 0.85rem 0;
    }
    .preview-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 0.45rem;
    }
    .preview-count-badge {
        background: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 6px;
    }
    .preview-line {
        font-size: 0.83rem;
        color: #475569;
        padding: 3px 0;
        border-bottom: 1px solid #F1F5F9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .preview-line:last-child {
        border-bottom: none;
    }

    .info-cards-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.8rem;
        margin-top: 0.9rem;
    }
    .soft-info-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    .soft-info-card h4 {
        margin: 0 0 4px 0 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: #172033 !important;
    }
    .soft-info-card p {
        margin: 0 !important;
        font-size: 0.82rem !important;
        color: #475569 !important;
        line-height: 1.45 !important;
    }
    @media (max-width: 900px) {
        .info-cards-row {
            grid-template-columns: 1fr;
        }
    }

    /* Results KPI Dashboard */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 0.9rem;
        margin-bottom: 1.1rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 27, 51, 0.04);
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
    }
    .kpi-card-blue::before { background: #1D4ED8; }
    .kpi-card-amber::before { background: #15803D; }
    .kpi-card-emerald::before { background: #1D4ED8; }
    .kpi-card-review::before { background: #B45309; }
    .kpi-card-danger::before { background: #B91C1C; }

    .kpi-value {
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.15;
        color: #172033;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #475569;
        font-weight: 600;
    }
    .kpi-subtext {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 3px;
    }

    .summary-callout {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 1rem;
        color: #1E3A8A;
        font-size: 0.92rem;
        line-height: 1.45;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem !important;
        border-bottom: 1px solid #DFDDD4 !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 6px 6px 0 0 !important;
        padding: 9px 15px !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #475569 !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #172033 !important;
        background-color: #EFECE5 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #1D4ED8 !important;
    }

    .section-heading {
        color: #172033;
        font-size: 1.12rem;
        font-weight: 600;
        margin: 0.95rem 0 0.3rem 0;
    }
    .section-desc {
        color: #475569;
        font-size: 0.88rem;
        line-height: 1.5;
        margin: 0 0 0.9rem 0;
    }

    /* Status Legend Bar */
    .status-legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 0.95rem;
        padding: 9px 14px;
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        align-items: center;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.8rem;
        color: #475569;
        font-weight: 500;
    }
    .status-swatch {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Cluster Cards */
    .group-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-left: 4px solid #15803D;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 27, 51, 0.04);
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
        font-size: 0.76rem;
        font-weight: 600;
        color: #15803D;
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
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
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 27, 51, 0.04);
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
        padding: 0.65rem 0.82rem;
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
        font-size: 0.74rem;
        font-weight: 600;
        color: #475569;
        background: #F1F5F9;
        border: 1px solid #E5E9F0;
        padding: 3px 8px;
        border-radius: 6px;
    }
    .candidate-callout {
        margin-top: 0.55rem;
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 3px solid #B45309;
        border-radius: 6px;
        padding: 0.5rem 0.78rem;
        font-size: 0.84rem;
        line-height: 1.45;
    }
    .match-badge {
        font-size: 0.74rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 6px;
    }
    .badge-high {
        background-color: #ECFDF5 !important;
        color: #15803D !important;
        border: 1px solid #BBF7D0 !important;
    }
    .badge-medium {
        background-color: #ECFDF5 !important;
        color: #15803D !important;
        border: 1px solid #BBF7D0 !important;
    }
    .badge-low {
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        border: 1px solid #CBD5E1 !important;
    }
    .badge-review {
        background-color: #FFFBEB !important;
        color: #B45309 !important;
        border: 1px solid #FDE68A !important;
    }
    .badge-danger {
        background-color: #FEF2F2 !important;
        color: #B91C1C !important;
        border: 1px solid #FECACA !important;
    }

    /* Graph Legend & Downloads */
    .graph-legend-container {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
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
        background: #EFF6FF;
        border: 2px solid #1D4ED8;
        display: inline-block;
    }
    .legend-line {
        width: 22px;
        height: 2px;
        background: #1D4ED8;
        display: inline-block;
    }
    .export-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
    }

    div[data-testid="stIFrame"] iframe {
        border: 1px solid #E5E3DC !important;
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

    # Light enterprise canvas matching workspace background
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
                "border": "#1D4ED8",
                "background": "#EFF6FF",
                "highlight": {"border": "#15803D", "background": "#ECFDF5"},
                "hover": {"border": "#1E40AF", "background": "#DBEAFE"},
            },
            "font": {
                "color": "#172033",
                "size": 13,
                "face": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
                "background": "rgba(255, 255, 255, 0.92)",
                "strokeWidth": 0,
            },
            "shape": "dot",
            "size": 18,
        },
        "edges": {
            "width": 1.8,
            "color": {
                "color": "rgba(29, 78, 216, 0.42)",
                "highlight": "#15803D",
                "hover": "#1D4ED8",
                "inherit": False,
            },
            "smooth": edge_smooth,
        },
        "interaction": {"hover": True, "tooltipDelay": 100},
        "physics": {
            "enabled": True,
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -2500,
                "centralGravity": 0.35,
                "springLength": 95,
                "springConstant": 0.04,
                "damping": 0.09,
                "avoidOverlap": 0.1,
            },
            "minVelocity": 0.75,
            "stabilization": {
                "enabled": True,
                "iterations": 150,
                "updateInterval": 25,
                "fit": True,
            },
        },
    }
    net.set_options(json.dumps(options))
    return net.generate_html()


def _render_workflow_strip(active_step):
    """Render the 4-stage product workflow indicator."""
    steps = [
        (1, "Upload Data"),
        (2, "Find Duplicates"),
        (3, "Review Results"),
        (4, "Download Results"),
    ]
    parts = ['<div class="workflow-strip">']
    for step_num, label in steps:
        if step_num < active_step:
            cls = "workflow-step workflow-step-done"
        elif step_num == active_step:
            cls = "workflow-step workflow-step-active"
        else:
            cls = "workflow-step"
        parts.append(
            f'<div class="{cls}"><span class="workflow-step-num">{step_num}</span><span>{label}</span></div>'
        )
    parts.append("</div>")
    render_html("".join(parts))


def _execute_pipeline_for_records(records, source_name, allow_external_translation):
    """Validate records and run deduplication analysis, updating session state cleanly."""
    with st.status("Finding duplicates across your records...", expanded=True) as status_indicator:
        try:
            validate_records_for_analysis(records)
            model = load_transformer_model()
            result = run_analysis_pipeline(
                records=records,
                translate_fn=lambda text: safe_translate(text, consent_enabled=allow_external_translation),
                clean_fn=clean_text,
                encode_fn=model.encode,
                similarity_fn=cosine_similarity,
                keyword_fn=extract_keywords,
                progress_callback=lambda msg: status_indicator.write(msg),
                batch_translate_fn=lambda batch: translate_records(
                    batch,
                    consent_enabled=allow_external_translation,
                ),
            )
        except UploadValidationError as exc:
            clear_analysis_state()
            st.error(f"Input limit exceeded: {exc}")
            status_indicator.update(label="Analysis Stopped", state="error")
            return False
        except ModelLoadError as exc:
            clear_analysis_state()
            st.error(f"Model error: {exc}")
            status_indicator.update(label="Analysis Failed", state="error")
            return False
        except PipelineExecutionError as exc:
            clear_analysis_state()
            st.error(f"Processing error: {exc}")
            status_indicator.update(label="Analysis Failed", state="error")
            return False
        else:
            translation_summary = result.get("translation_summary")
            if not result["cleaned_data"]:
                clear_analysis_state()
                if translation_summary and translation_summary.fallback_count > 0:
                    st.error(
                        "No valid records remain after text cleaning. "
                        f"External translation fell back to original text for {translation_summary.fallback_count} "
                        "record(s)."
                    )
                else:
                    st.error("No valid records remain after text cleaning.")
                status_indicator.update(label="Analysis Failed", state="error")
                return False

            st.session_state["embeddings"] = result["embeddings"]
            st.session_state["similarity_matrix"] = result["similarity_matrix"]
            st.session_state["hybrid_matrix"] = result.get("hybrid_matrix")
            st.session_state["pair_analyses"] = result.get("pair_analyses", {})
            st.session_state["cleaned_data"] = result["cleaned_data"]
            st.session_state["original_data"] = result["original_data"]
            st.session_state["record_indices"] = result.get("record_indices")
            st.session_state["keywords"] = result["keywords"]
            st.session_state["translation_summary"] = translation_summary
            st.session_state["input_source_name"] = source_name
            st.session_state["run_id"] += 1
            status_indicator.update(label="Analysis Complete", state="complete", expanded=False)
            return True


def _compute_current_results_context():
    """Gather derived clusters, matched pairs, review candidates, and conflicts from session state."""
    original_data = st.session_state["original_data"]
    cleaned_data = st.session_state["cleaned_data"]
    raw_similarity_matrix = st.session_state["similarity_matrix"]
    hybrid_matrix = st.session_state.get("hybrid_matrix")
    pair_analyses = st.session_state.get("pair_analyses") or {}
    similarity_matrix = hybrid_matrix if hybrid_matrix is not None else raw_similarity_matrix
    item_keywords = st.session_state["keywords"] or {}
    threshold = float(st.session_state.get("threshold", 0.75))
    raw_record_indices = st.session_state.get("record_indices")
    if isinstance(raw_record_indices, list) and len(raw_record_indices) == len(original_data):
        record_indices = raw_record_indices
    else:
        record_indices = list(range(len(original_data)))

    groups = compute_connected_clusters(
        similarity_matrix,
        threshold,
        record_count=len(cleaned_data),
    )
    detailed_pairs = extract_threshold_pairs(
        similarity_matrix,
        threshold,
        record_count=len(cleaned_data),
    )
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
    return {
        "original_data": original_data,
        "cleaned_data": cleaned_data,
        "raw_similarity_matrix": raw_similarity_matrix,
        "similarity_matrix": similarity_matrix,
        "pair_analyses": pair_analyses,
        "item_keywords": item_keywords,
        "record_indices": record_indices,
        "threshold": threshold,
        "groups": groups,
        "detailed_pairs": detailed_pairs,
        "blocked_review_pairs": blocked_review_pairs,
        "candidate_review_pairs": candidate_review_pairs,
        "source_name": st.session_state.get("input_source_name", "Manual Text Input"),
    }


def _resolve_pair_details(ctx, pair_i, pair_j):
    cached = ctx["pair_analyses"].get((pair_i, pair_j))
    if cached is not None:
        return cached
    raw_sem = float(ctx["raw_similarity_matrix"][pair_i][pair_j])
    if clean_text(ctx["original_data"][pair_i]) == clean_text(ctx["original_data"][pair_j]):
        return {
            "semantic_score": raw_sem,
            "detected_signals": [],
            "risk_flags": [],
            "human_review_recommended": False,
        }
    res = analyze_pair(ctx["original_data"][pair_i], ctx["original_data"][pair_j], raw_sem)
    return {
        "semantic_score": float(res.semantic_score),
        "detected_signals": list(res.detected_signals),
        "risk_flags": list(res.risk_flags),
        "human_review_recommended": bool(res.human_review_recommended),
    }


def _render_graph_panel(ctx, checkbox_key):
    """Render cached PyVis similarity graph with scalability caption and legend."""
    original_data = ctx["original_data"]
    similarity_matrix = ctx["similarity_matrix"]
    threshold = ctx["threshold"]

    graph_ctrl_cols = st.columns([1.2, 0.8], gap="medium")
    with graph_ctrl_cols[0]:
        render_html("""
        <div class="graph-legend-container">
            <div class="legend-item"><span class="legend-dot"></span> Record Node (hover for full text)</div>
            <div class="legend-item"><span class="legend-line"></span> Semantic Link (Score &ge; Threshold)</div>
        </div>
        """)
    with graph_ctrl_cols[1]:
        expand_graph = st.checkbox("Expand Graph Height", value=False, key=checkbox_key)

    graph_height = 700 if expand_graph else 520
    graph_selection = select_graph_subgraph(original_data, similarity_matrix, threshold)
    if graph_selection.is_truncated:
        st.info(
            f"Graph visualization is capped at {MAX_GRAPH_NODES} nodes and {MAX_GRAPH_EDGES} edges "
            f"for responsive rendering: showing {graph_selection.shown_nodes} of {graph_selection.total_nodes} nodes "
            f"and {graph_selection.shown_edges} of {graph_selection.total_edges} qualifying edges "
            "(prioritizing duplicate clusters and strongest hybrid-similarity links). "
            f"Visualization limits apply to this graph only — summary counts, duplicate groups, pairs, and reports reflect all {graph_selection.total_nodes} records."
        )

    graph_cache_key = (st.session_state.get("run_id"), float(threshold), int(graph_height))
    if (
        st.session_state.get("_cached_graph_key") == graph_cache_key
        and st.session_state.get("_cached_graph_html")
    ):
        graph_html = st.session_state["_cached_graph_html"]
    else:
        graph_html = create_graph(original_data, similarity_matrix, threshold, height=graph_height)
        st.session_state["_cached_graph_key"] = graph_cache_key
        st.session_state["_cached_graph_html"] = graph_html

    components.html(graph_html, height=graph_height + 10)


def _render_matrix_panel(ctx):
    """Render formatted raw Cosine Similarity Matrix preserving full float precision."""
    original_data = ctx["original_data"]
    record_indices = ctx["record_indices"]
    raw_similarity_matrix = ctx["raw_similarity_matrix"]

    normalized_texts = [" ".join(text.split()) for text in original_data]
    matrix_labels = [
        f"Item {record_indices[idx] + 1} ({norm_text[:28]}...)"
        if len(norm_text) > 28
        else f"Item {record_indices[idx] + 1} ({norm_text})"
        for idx, norm_text in enumerate(normalized_texts)
    ]
    df_matrix = pd.DataFrame(raw_similarity_matrix, columns=matrix_labels, index=matrix_labels)
    matrix_column_config = {
        col_label: st.column_config.NumberColumn(col_label, format="%.3f", width="small")
        for col_label in matrix_labels
    }
    matrix_height = min(480, max(220, 42 + 35 * len(original_data)))
    st.dataframe(
        df_matrix,
        use_container_width=True,
        height=matrix_height,
        column_config=matrix_column_config,
    )
    truncated_count = sum(1 for t in normalized_texts if len(t) > 28)
    caption_parts = [
        f"Matrix dimensions: {len(original_data)} x {len(original_data)} records (3-decimal display formatting; full floating-point precision preserved)."
    ]
    if truncated_count:
        caption_parts.append(
            f"{truncated_count} long label(s) abbreviated in headers — view full text in Results tabs."
        )
    st.caption(" ".join(caption_parts))


def _render_confirmed_duplicates_section(ctx):
    """Render plain-English confirmed duplicate groups and pairs."""
    groups = ctx["groups"]
    detailed_pairs = ctx["detailed_pairs"]
    original_data = ctx["original_data"]
    cleaned_data = ctx["cleaned_data"]
    record_indices = ctx["record_indices"]
    item_keywords = ctx["item_keywords"]
    threshold = ctx["threshold"]

    render_html("<h3 class='section-heading'>Confirmed Duplicate Groups</h3>")
    render_html(
        f"<p class='section-desc'>Records expressing the same information at or above your matching threshold ({threshold:.2f}) with no blocking conflicts. Your original data remains untouched.</p>"
    )

    max_displayed_groups = 100
    if not groups:
        st.info(
            "No confirmed duplicate groups were found at the current threshold. "
            "Check Potential Matches for close matches, or adjust sensitivity in Advanced Settings."
        )
    else:
        for idx, group in enumerate(groups[:max_displayed_groups]):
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

    if detailed_pairs:
        render_html("<h4 class='section-heading' style='margin-top:1.15rem;'>Confirmed Duplicate Pairs</h4>")
        max_displayed_matches = 100
        _strength_display_map = {
            "EXACT DUPLICATE": "Exact Match",
            "CRITICAL": "Strength: High",
            "MODERATE": "Strength: Moderate",
            "LOW": "Strength: Low",
        }
        for idx, (i, j, score) in enumerate(detailed_pairs[:max_displayed_matches]):
            words1 = set(cleaned_data[i].split())
            words2 = set(cleaned_data[j].split())
            common_tokens = sorted(words1.intersection(words2))
            common_str = ", ".join(common_tokens) if common_tokens else "None (Meaning-based match)"
            _, raw_band = classify_match_severity(
                score,
                is_exact_duplicate=(original_data[i] == original_data[j]),
            )
            strength_label = _strength_display_map.get(raw_band, "Strength: Confirmed")
            analysis = _resolve_pair_details(ctx, i, j)
            sem_score = analysis.get("semantic_score", float(ctx["raw_similarity_matrix"][i][j]))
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
                f"Showing first {max_displayed_matches} of {len(detailed_pairs)} confirmed duplicate pairs."
            )


def _render_potential_matches_section(ctx):
    """Render sub-threshold candidate review pairs clearly separated from confirmed duplicates."""
    candidate_review_pairs = ctx["candidate_review_pairs"]
    original_data = ctx["original_data"]
    cleaned_data = ctx["cleaned_data"]
    record_indices = ctx["record_indices"]
    threshold = ctx["threshold"]

    render_html("<h3 class='section-heading'>Potential Matches &mdash; Human Review</h3>")
    render_html(
        f"<p class='section-desc'>Similar records that scored slightly below the confirmation cutoff ({threshold:.2f}) with zero detected factual conflicts. Review side by side before deciding whether to treat them as duplicates &mdash; they are never auto-grouped.</p>"
    )
    if not candidate_review_pairs:
        st.info("No borderline or potential matches requiring human review were detected.")
        return

    max_displayed_alerts = 50
    for cand_idx, item in enumerate(candidate_review_pairs[:max_displayed_alerts]):
        i = item["i"]
        j = item["j"]
        words1 = set(cleaned_data[i].split())
        words2 = set(cleaned_data[j].split())
        common_tokens = sorted(words1.intersection(words2))
        common_str = ", ".join(common_tokens) if common_tokens else "None (Meaning-based match)"
        analysis = item.get("analysis") or _resolve_pair_details(ctx, i, j)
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
                review_reason_text=item.get("reason") or "Borderline semantic similarity with zero critical conflicts",
                strength_label="Not Auto-Grouped",
                threshold=threshold,
                is_subthreshold=True,
                side_by_side=True,
            )
        )
    if len(candidate_review_pairs) > max_displayed_alerts:
        st.info(
            f"Showing top {max_displayed_alerts} of {len(candidate_review_pairs)} potential match candidates."
        )


def _render_critical_differences_section(ctx):
    """Render high-similarity pairs blocked from duplicate grouping due to factual differences."""
    blocked_review_pairs = ctx["blocked_review_pairs"]
    original_data = ctx["original_data"]
    cleaned_data = ctx["cleaned_data"]
    record_indices = ctx["record_indices"]
    threshold = ctx["threshold"]

    render_html("<h3 class='section-heading'>Critical Differences (Protected from Auto-Grouping)</h3>")
    render_html(
        f"<p class='section-desc'>Records with high textual similarity (&ge; {threshold:.2f}) that contain different amounts, dates, IDs, entities, roles, negations, or event sequences. Kept separate automatically so important differences are never merged away.</p>"
    )
    if not blocked_review_pairs:
        st.success("No critical factual conflicts were flagged across similar records.")
        return

    max_displayed_alerts = 50
    for alert_idx, item in enumerate(blocked_review_pairs[:max_displayed_alerts]):
        i = item["i"]
        j = item["j"]
        words1 = set(cleaned_data[i].split())
        words2 = set(cleaned_data[j].split())
        common_tokens = sorted(words1.intersection(words2))
        common_str = ", ".join(common_tokens) if common_tokens else "None (Meaning-based match)"
        analysis = item.get("analysis") or _resolve_pair_details(ctx, i, j)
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
                card_prefix="Critical Difference",
                strength_label=f"Semantic: {float(item['semantic_score']):.2f}",
                side_by_side=True,
            )
        )
    if len(blocked_review_pairs) > max_displayed_alerts:
        st.info(
            f"Showing top {max_displayed_alerts} of {len(blocked_review_pairs)} critical-difference alerts."
        )


def _set_page(page_name):
    """Switch active workspace page cleanly before script execution."""
    st.session_state["active_page"] = page_name


def _reset_results_cb():
    """Clear active results and return to Find Duplicates."""
    clear_analysis_state()
    st.session_state["active_page"] = "Find Duplicates"


def _sync_input_channel():
    st.session_state["input_channel"] = st.session_state.get("_w_input_channel", "Manual Feed")


def _sync_manual_text():
    st.session_state["manual_input_text"] = st.session_state.get("_w_manual_text", "")


def _sync_settings():
    if "_w_threshold" in st.session_state:
        st.session_state["threshold"] = float(st.session_state["_w_threshold"])
    if "_w_consent" in st.session_state:
        st.session_state["allow_external_translation"] = bool(st.session_state["_w_consent"])


def _queue_find_duplicates():
    """Snapshot current inputs before page transition and mark analysis pending."""
    channel = st.session_state.get("_w_input_channel", st.session_state["input_channel"])
    st.session_state["input_channel"] = channel
    if "_w_manual_text" in st.session_state:
        st.session_state["manual_input_text"] = st.session_state["_w_manual_text"]
    st.session_state["_pending_run"] = True
    st.session_state["_pending_channel"] = channel
    st.session_state["_pending_manual_text"] = st.session_state["manual_input_text"]
    st.session_state["_pending_csv_file"] = st.session_state.get("_w_csv_file")
    st.session_state["_pending_pdf_file"] = st.session_state.get("_w_pdf_file")


def _render_no_results_empty_state(target_label):
    """Guide users back to Find Duplicates when visiting result pages before running analysis."""
    st.info(
        f"No analysis results are available yet to display {target_label}. "
        "Upload a file or enter text on Find Duplicates to begin."
    )
    st.button(
        "Go to Find Duplicates",
        type="primary",
        key=f"go_find_{target_label}",
        on_click=_set_page,
        args=("Find Duplicates",),
    )


# Handle queued Find Duplicates execution before rendering navigation/workspace
_pending_feedback = None
if st.session_state.pop("_pending_run", False):
    _pend_channel = st.session_state.pop("_pending_channel", "Manual Feed")
    _pend_records = []
    _pend_source = "Manual Text Input"
    _pend_err = None

    if _pend_channel == "Manual Feed":
        user_input = st.session_state.pop("_pending_manual_text", "")
        _pend_source = "Manual Text Input"
        if user_input:
            try:
                _pend_records = parse_manual_records(user_input)
            except UploadValidationError as exc:
                _pend_err = f"Validation error: {exc}"
    elif _pend_channel == "CSV Spreadsheet":
        _csv_file = st.session_state.pop("_pending_csv_file", None)
        if _csv_file is not None:
            _pend_source = getattr(_csv_file, "name", "Uploaded CSV")
            try:
                raw_bytes = read_uploaded_file_bytes(_csv_file, "CSV")
                _pend_records = parse_csv_bytes(raw_bytes)
            except UploadValidationError as exc:
                _pend_err = f"Unable to read CSV: {exc}"
    elif _pend_channel == "PDF Document":
        _pdf_file = st.session_state.pop("_pending_pdf_file", None)
        if _pdf_file is not None:
            _pend_source = getattr(_pdf_file, "name", "Uploaded PDF")
            try:
                raw_bytes = read_uploaded_file_bytes(_pdf_file, "PDF")
                _pend_records = parse_pdf_bytes(raw_bytes)
            except UploadValidationError as exc:
                _pend_err = f"Unable to read PDF: {exc}"

    if _pend_err:
        clear_analysis_state()
        _pending_feedback = ("error", _pend_err)
    elif not _pend_records:
        clear_analysis_state()
        _pending_feedback = (
            "warning",
            "No records to analyze yet. Please enter text or upload a CSV or PDF file above.",
        )
    else:
        succeeded = _execute_pipeline_for_records(
            _pend_records,
            source_name=_pend_source,
            allow_external_translation=bool(st.session_state["allow_external_translation"]),
        )
        if succeeded:
            st.session_state["active_page"] = "Analysis Results"


# 6. DARK NAVY SIDEBAR NAVIGATION
with st.sidebar:
    render_html("""
    <div class="nav-brand">
        <div class="nav-brand-row">
            <span class="nav-brand-badge"></span>
            <h2 class="nav-brand-title">DupDetector <span>AI</span></h2>
        </div>
        <p class="nav-brand-sub">Document &amp; Data Deduplication</p>
    </div>
    """)

    has_results = st.session_state.get("similarity_matrix") is not None

    render_html('<div class="nav-group-label">MAIN WORKSPACE</div>')
    for page_name in _PAGES_MAIN:
        btn_type = "primary" if st.session_state["active_page"] == page_name else "secondary"
        st.button(
            page_name,
            key=f"nav_{page_name}",
            type=btn_type,
            use_container_width=True,
            on_click=_set_page,
            args=(page_name,),
        )

    render_html('<div class="nav-group-label">ADVANCED</div>')
    for page_name in _PAGES_ADVANCED:
        btn_type = "primary" if st.session_state["active_page"] == page_name else "secondary"
        st.button(
            page_name,
            key=f"nav_{page_name}",
            type=btn_type,
            use_container_width=True,
            on_click=_set_page,
            args=(page_name,),
        )

    render_html('<div class="nav-group-label">INFORMATION</div>')
    for page_name in _PAGES_INFO:
        btn_type = "primary" if st.session_state["active_page"] == page_name else "secondary"
        st.button(
            page_name,
            key=f"nav_{page_name}",
            type=btn_type,
            use_container_width=True,
            on_click=_set_page,
            args=(page_name,),
        )

    if has_results:
        rec_count = len(st.session_state.get("original_data") or [])
        render_html(
            f"""
            <div class="sidebar-status-box">
                <div class="sidebar-status-title">ACTIVE ANALYSIS</div>
                <div class="sidebar-status-text">{rec_count} records processed<br>Threshold: {st.session_state['threshold']:.2f}</div>
            </div>
            """
        )
        st.button(
            "Reset Current Results",
            key="sidebar_reset_results",
            use_container_width=True,
            on_click=_reset_results_cb,
        )
    else:
        render_html(
            f"""
            <div class="sidebar-status-box">
                <div class="sidebar-status-title">ENGINE STATUS</div>
                <div class="sidebar-status-text">Ready &middot; Local analysis<br>Default cutoff: {st.session_state['threshold']:.2f}</div>
            </div>
            """
        )


# 7. MAIN WORKSPACE PAGE ROUTER
active_page = st.session_state["active_page"]

if active_page == "Find Duplicates":
    _render_workflow_strip(active_step=1)

    render_html("""
    <div class="page-hero">
        <h1>Find duplicates. Clean your data. Save time.</h1>
        <p>Upload your documents or data files. Identify duplicate records, similar information and potential conflicts with multilingual AI.</p>
    </div>
    """)

    render_html("""
    <div class="upload-workspace-banner">
        <div class="upload-workspace-title">Step 1: Choose how to provide your records</div>
        <p class="upload-workspace-sub">Paste text lines directly, upload a single CSV spreadsheet, or upload a searchable PDF document. All files stay local unless external translation is explicitly enabled in Advanced Settings.</p>
    </div>
    """)

    option = st.radio(
        "Select Input Source",
        ["Manual Feed", "CSV Spreadsheet", "PDF Document"],
        index=["Manual Feed", "CSV Spreadsheet", "PDF Document"].index(
            st.session_state.get("input_channel", "Manual Feed")
        ),
        key="_w_input_channel",
        on_change=_sync_input_channel,
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state["input_channel"] = option

    data = []
    input_validation_error = False
    current_source_name = "Manual Text Input"
    max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)

    if option == "Manual Feed":
        st.caption(
            f"Enter or paste one record per line (blank lines skipped; up to {MAX_RECORDS:,} lines). Sample multilingual records are pre-filled so you can test right away."
        )
        user_input = st.text_area(
            "Records Input",
            value=st.session_state["manual_input_text"],
            key="_w_manual_text",
            on_change=_sync_manual_text,
            height=190,
            label_visibility="collapsed",
        )
        st.session_state["manual_input_text"] = user_input
        current_source_name = "Manual Text Input"
        if user_input:
            try:
                data = parse_manual_records(user_input)
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"Validation error: {exc}")

    elif option == "CSV Spreadsheet":
        st.caption(
            f"Supported format: Single UTF-8 .csv file up to {max_mb} MB and {MAX_RECORDS:,} rows. Records are read from the first column."
        )
        file = st.file_uploader(
            "Upload CSV File",
            type=["csv"],
            key="_w_csv_file",
            label_visibility="collapsed",
        )
        if file:
            current_source_name = getattr(file, "name", "Uploaded CSV")
            try:
                raw_bytes = read_uploaded_file_bytes(file, "CSV")
                data = parse_csv_bytes(raw_bytes)
                st.success(f"Validated '{current_source_name}': {len(data)} record(s) ready.")
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"Unable to read CSV: {exc}")

    elif option == "PDF Document":
        st.caption(
            f"Supported format: Single searchable .pdf document up to {max_mb} MB, {MAX_PDF_PAGES} pages, and {MAX_RECORDS:,} extracted lines. Scanned image-only PDFs are not supported."
        )
        file = st.file_uploader(
            "Upload PDF File",
            type=["pdf"],
            key="_w_pdf_file",
            label_visibility="collapsed",
        )
        if file:
            current_source_name = getattr(file, "name", "Uploaded PDF")
            try:
                raw_bytes = read_uploaded_file_bytes(file, "PDF")
                data = parse_pdf_bytes(raw_bytes)
                st.success(f"Validated '{current_source_name}': {len(data)} text line(s) extracted.")
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"Unable to read PDF: {exc}")

    if _pending_feedback is not None:
        level, msg = _pending_feedback
        if level == "warning":
            st.warning(msg)
        elif level == "error" and not input_validation_error:
            st.error(msg)

    # Record Count & Sample Preview
    if data and not input_validation_error:
        preview_rows = "".join(
            f'<div class="preview-line"><strong>#{idx + 1}:</strong> {html.escape(item[:140])}</div>'
            for idx, item in enumerate(data[:4])
        )
        more_note = (
            f'<div style="font-size:0.76rem; color:#64748B; margin-top:4px;">Showing first 4 of {len(data)} records.</div>'
            if len(data) > 4
            else ""
        )
        render_html(
            f"""
            <div class="preview-card">
                <div class="preview-header">
                    <strong style="font-size:0.86rem; color:#172033;">Input Preview ({html.escape(current_source_name)})</strong>
                    <span class="preview-count-badge">{len(data)} record(s) ready</span>
                </div>
                {preview_rows}
                {more_note}
            </div>
            """
        )

    action_cols = st.columns([1.4, 1.0], gap="medium")
    with action_cols[0]:
        st.button(
            "Find Duplicates",
            type="primary",
            key="run_find_duplicates_btn",
            use_container_width=True,
            on_click=_queue_find_duplicates,
        )
    with action_cols[1]:
        st.button(
            "Adjust Matching Settings",
            type="secondary",
            key="open_settings_from_home",
            use_container_width=True,
            on_click=_set_page,
            args=("Advanced Settings",),
        )

    render_html("""
    <div class="info-cards-row">
        <div class="soft-info-card">
            <h4>Confirmed Duplicates</h4>
            <p>Groups exact copies and equivalent phrasing together so teams can review redundant entries in seconds.</p>
        </div>
        <div class="soft-info-card">
            <h4>Human Review Queue</h4>
            <p>Highlights close matches that deserve a quick human check without ever merging them automatically.</p>
        </div>
        <div class="soft-info-card">
            <h4>Conflict Protection</h4>
            <p>Keeps records with differing amounts, dates, IDs, entities, or negations safely separated.</p>
        </div>
    </div>
    """)


elif active_page == "Analysis Results":
    if st.session_state["similarity_matrix"] is None:
        _render_workflow_strip(active_step=2)
        render_html('<div class="page-hero"><h1>Analysis Results</h1><p>Review confirmed duplicates, potential matches, and protected conflicts once your data is analyzed.</p></div>')
        _render_no_results_empty_state("analysis results")
    else:
        _render_workflow_strip(active_step=3)
        ctx = _compute_current_results_context()
        total_records = len(ctx["original_data"])
        total_matches = len(ctx["detailed_pairs"])
        total_groups = len(ctx["groups"])
        potential_count = len(ctx["candidate_review_pairs"])
        critical_count = len(ctx["blocked_review_pairs"])
        threshold = ctx["threshold"]

        header_cols = st.columns([2.2, 0.8], gap="medium")
        with header_cols[0]:
            render_html(
                f"""
                <div class="page-hero" style="margin-bottom:0.5rem;">
                    <h1>Analysis Results</h1>
                    <p>Source: <strong>{clean_html_for_markdown(ctx['source_name'])}</strong> &middot; Sensitivity cutoff: {threshold:.2f}</p>
                </div>
                """
            )
        with header_cols[1]:
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Download Reports (CSV)",
                type="primary",
                key="results_open_downloads",
                use_container_width=True,
                on_click=_set_page,
                args=("Downloads",),
            )

        kpi_html = f"""
        <div class="kpi-container">
            <div class="kpi-card kpi-card-blue">
                <div class="kpi-value">{total_records}</div>
                <div class="kpi-label">Total Records Analyzed</div>
                <div class="kpi-subtext">Original entries preserved</div>
            </div>
            <div class="kpi-card kpi-card-amber">
                <div class="kpi-value">{total_matches}</div>
                <div class="kpi-label">Confirmed Duplicate Pairs</div>
                <div class="kpi-subtext">In {total_groups} duplicate group(s) (&ge; {threshold:.2f})</div>
            </div>
            <div class="kpi-card kpi-card-review">
                <div class="kpi-value">{potential_count}</div>
                <div class="kpi-label">Potential Matches (Review)</div>
                <div class="kpi-subtext">Needs human verification</div>
            </div>
            <div class="kpi-card kpi-card-danger">
                <div class="kpi-value">{critical_count}</div>
                <div class="kpi-label">Critical Differences</div>
                <div class="kpi-subtext">Factual conflicts kept separate</div>
            </div>
        </div>
        """
        render_html(kpi_html)

        render_html(
            f"""
            <div class="summary-callout">
                <strong>Summary:</strong> Analyzed <strong>{total_records}</strong> records &mdash; found <strong>{total_matches}</strong> confirmed duplicate pair(s) across <strong>{total_groups}</strong> group(s), <strong>{potential_count}</strong> potential match(es) requiring human review, and <strong>{critical_count}</strong> critical difference(s) automatically kept separate.
            </div>
            """
        )

        translation_summary = st.session_state.get("translation_summary")
        if translation_summary and translation_summary.fallback_count > 0:
            reason_summary = ", ".join(
                f"{reason}: {count}"
                for reason, count in sorted(translation_summary.failure_reasons.items())
            )
            st.warning(
                f"Translation fell back to original text for {translation_summary.fallback_count} "
                f"of {translation_summary.total} record(s) ({reason_summary}). "
                "Multilingual matching accuracy may be reduced."
            )
        elif translation_summary and any(
            res.status == STATUS_SKIPPED_DISABLED and not res.original_text.isascii()
            for res in translation_summary.results
        ):
            st.info(
                "Non-English text was analyzed locally without external translation using multilingual semantic matching. "
                "You can optionally enable Google Translate in Advanced Settings."
            )

        tab1, tab2, tab3, tab4 = st.tabs([
            f"A. Confirmed Duplicates ({total_matches})",
            f"B. Potential Matches — Human Review ({potential_count})",
            f"C. Critical Differences ({critical_count})",
            "D. Advanced Analysis",
        ])

        with tab1:
            _render_confirmed_duplicates_section(ctx)

        with tab2:
            _render_potential_matches_section(ctx)

        with tab3:
            _render_critical_differences_section(ctx)

        with tab4:
            render_html("<h3 class='section-heading'>Advanced Technical Views</h3>")
            render_html(
                "<p class='section-desc'>Explore cluster connections visually or inspect full pairwise cosine similarity scores.</p>"
            )
            adv_btns = st.columns(3, gap="medium")
            with adv_btns[0]:
                st.button(
                    "Open Full Similarity Graph",
                    key="tab4_open_graph",
                    use_container_width=True,
                    on_click=_set_page,
                    args=("Similarity Network Graph",),
                )
            with adv_btns[1]:
                st.button(
                    "Open Full Matrix View",
                    key="tab4_open_matrix",
                    use_container_width=True,
                    on_click=_set_page,
                    args=("Cosine Similarity Matrix",),
                )
            with adv_btns[2]:
                st.button(
                    "Open Advanced Settings",
                    key="tab4_open_settings",
                    use_container_width=True,
                    on_click=_set_page,
                    args=("Advanced Settings",),
                )

            render_html("<h4 class='section-heading'>Similarity Network Graph</h4>")
            _render_graph_panel(ctx, checkbox_key="tab4_expand_graph")
            render_html("<h4 class='section-heading'>Cosine Similarity Matrix</h4>")
            _render_matrix_panel(ctx)


elif active_page == "Downloads":
    if st.session_state["similarity_matrix"] is None:
        _render_workflow_strip(active_step=4)
        render_html('<div class="page-hero"><h1>Downloads</h1><p>Export structured CSV audit reports once analysis is complete.</p></div>')
        _render_no_results_empty_state("downloadable reports")
    else:
        _render_workflow_strip(active_step=4)
        ctx = _compute_current_results_context()

        render_html("""
        <div class="page-hero">
            <h1>Download Results</h1>
            <p>Export verified CSV reports with original record numbers and full text preserved. No original data is modified or deleted.</p>
        </div>
        """)

        df_dups = build_duplicate_records_report(
            ctx["original_data"],
            ctx["groups"],
            ctx["detailed_pairs"],
            ctx["raw_similarity_matrix"],
            record_indices=ctx["record_indices"],
            source_name=ctx["source_name"],
        )
        df_potential = build_potential_matches_report(
            ctx["original_data"],
            ctx["candidate_review_pairs"],
            ctx["threshold"],
            record_indices=ctx["record_indices"],
            source_name=ctx["source_name"],
        )
        df_conflicts = build_critical_differences_report(
            ctx["original_data"],
            ctx["blocked_review_pairs"],
            pair_analyses=ctx["pair_analyses"],
            record_indices=ctx["record_indices"],
            source_name=ctx["source_name"],
        )
        df_summary = build_analysis_summary_report(
            total_records=len(ctx["original_data"]),
            total_groups=len(ctx["groups"]),
            total_matches=len(ctx["detailed_pairs"]),
            potential_matches_count=len(ctx["candidate_review_pairs"]),
            critical_differences_count=len(ctx["blocked_review_pairs"]),
            threshold=ctx["threshold"],
            source_name=ctx["source_name"],
            external_translation_enabled=bool(st.session_state["allow_external_translation"]),
        )

        st.info(
            "Safe Export Policy: These CSV exports are read-only audit reports. DupDetector AI never removes records, "
            "merges clusters, or overwrites conflicting facts automatically. Automated cleaned-dataset generation with "
            "user-approved retention rules is planned for T-20."
        )

        exports = [
            (
                "Duplicate Records Report",
                f"{len(df_dups)} confirmed duplicate pair(s) with group assignments and original line numbers.",
                df_dups,
                "dupdetector_duplicate_records.csv",
                "dl_duplicates",
            ),
            (
                "Potential Matches Report",
                f"{len(df_potential)} human-review candidate pair(s) (never auto-grouped).",
                df_potential,
                "dupdetector_potential_matches.csv",
                "dl_potential",
            ),
            (
                "Critical Differences Report",
                f"{len(df_conflicts)} high-similarity conflict alert(s) blocked from duplicate grouping.",
                df_conflicts,
                "dupdetector_critical_differences.csv",
                "dl_conflicts",
            ),
            (
                "Analysis Summary",
                "High-level counts, sensitivity threshold, source metadata, and data-integrity policy.",
                df_summary,
                "dupdetector_analysis_summary.csv",
                "dl_summary",
            ),
        ]

        for title, desc, df_report, filename, btn_key in exports:
            col_info, col_btn = st.columns([2.2, 0.9], gap="medium")
            with col_info:
                render_html(
                    f"""
                    <div class="export-card" style="margin-bottom:0.4rem;">
                        <strong style="font-size:0.98rem; color:#172033;">{title}</strong>
                        <p style="margin:3px 0 0 0; font-size:0.84rem; color:#475569;">{desc}</p>
                    </div>
                    """
                )
            with col_btn:
                st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
                st.download_button(
                    label=f"Download {title} (CSV)",
                    data=dataframe_to_csv_bytes(df_report),
                    file_name=filename,
                    mime="text/csv",
                    key=btn_key,
                    use_container_width=True,
                )
            with st.expander(f"Preview {title} ({len(df_report)} row(s))", expanded=False):
                st.dataframe(df_report, use_container_width=True, height=min(280, max(120, 42 + 35 * len(df_report))))


elif active_page == "Advanced Analysis":
    if st.session_state["similarity_matrix"] is None:
        render_html('<div class="page-hero"><h1>Advanced Analysis</h1><p>Detailed similarity metrics, conflict signals, and diagnostic tools.</p></div>')
        _render_no_results_empty_state("advanced diagnostics")
    else:
        ctx = _compute_current_results_context()
        render_html('<div class="page-hero"><h1>Advanced Analysis</h1><p>Inspect detailed scoring bands, conflict signals, network topology, and raw cosine matrices.</p></div>')
        adv_tab1, adv_tab2, adv_tab3 = st.tabs([
            "Conflict & Score Diagnostics",
            "Similarity Network Graph",
            "Cosine Similarity Matrix",
        ])
        with adv_tab1:
            _render_confirmed_duplicates_section(ctx)
            _render_potential_matches_section(ctx)
            _render_critical_differences_section(ctx)
        with adv_tab2:
            _render_graph_panel(ctx, checkbox_key="adv_page_expand_graph")
        with adv_tab3:
            _render_matrix_panel(ctx)


elif active_page == "Similarity Network Graph":
    if st.session_state["similarity_matrix"] is None:
        render_html('<div class="page-hero"><h1>Similarity Network Graph</h1><p>Interactive topology showing how duplicate records cluster together.</p></div>')
        _render_no_results_empty_state("the similarity network graph")
    else:
        ctx = _compute_current_results_context()
        render_html('<div class="page-hero"><h1>Similarity Network Graph</h1><p>Click any node to highlight directly connected duplicates. Hover to read the full record text.</p></div>')
        _render_graph_panel(ctx, checkbox_key="dedicated_page_expand_graph")


elif active_page == "Cosine Similarity Matrix":
    if st.session_state["similarity_matrix"] is None:
        render_html('<div class="page-hero"><h1>Cosine Similarity Matrix</h1><p>Pairwise semantic similarity matrix across all cleaned input records.</p></div>')
        _render_no_results_empty_state("the similarity matrix")
    else:
        ctx = _compute_current_results_context()
        render_html('<div class="page-hero"><h1>Cosine Similarity Matrix</h1><p>Raw pairwise semantic cosine similarity values calculated prior to hybrid conflict adjustments.</p></div>')
        _render_matrix_panel(ctx)


elif active_page == "Advanced Settings":
    render_html("""
    <div class="page-hero">
        <h1>Advanced Settings</h1>
        <p>Customize duplicate sensitivity and optional external translation preferences.</p>
    </div>
    """)

    render_html("""
    <div class="export-card">
        <strong style="color:#172033;">Matching Sensitivity</strong>
        <p style="margin:3px 0 0 0; font-size:0.86rem; color:#475569;">The default threshold of <strong>0.75</strong> balances precision across exact duplicates, paraphrases, and multilingual equivalents. Raising it requires closer wording; lowering it groups broader semantic matches.</p>
    </div>
    """)

    new_threshold = st.slider(
        "Similarity Cutoff Threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state["threshold"]),
        step=0.05,
        key="_w_threshold",
        on_change=_sync_settings,
        help="Minimum hybrid score required for confirmed duplicate grouping (production default: 0.75).",
    )
    st.session_state["threshold"] = float(new_threshold)

    render_html("<div style='height:0.5rem;'></div>")
    new_consent = st.checkbox(
        "Allow sending records that require translation to Google Translate",
        value=bool(st.session_state["allow_external_translation"]),
        key="_w_consent",
        on_change=_sync_settings,
    )
    st.session_state["allow_external_translation"] = bool(new_consent)
    st.caption(
        "External provider notice: Google Translate is an external third-party service. "
        "When checked, only records requiring translation (non-English or ambiguous text) "
        "are sent externally; when unchecked, no text leaves this application. Do not "
        "submit confidential, personal, or sensitive information."
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    btn_cols = st.columns([1, 1], gap="medium")
    with btn_cols[0]:
        st.button(
            "Back to Find Duplicates",
            type="primary",
            key="settings_back_home",
            use_container_width=True,
            on_click=_set_page,
            args=("Find Duplicates",),
        )
    with btn_cols[1]:
        if st.session_state["similarity_matrix"] is not None:
            st.button(
                "View Updated Results",
                type="secondary",
                key="settings_view_results",
                use_container_width=True,
                on_click=_set_page,
                args=("Analysis Results",),
            )


elif active_page == "How It Works":
    render_html("""
    <div class="page-hero">
        <h1>How It Works</h1>
        <p>DupDetector AI helps teams clean documents and datasets in four straightforward steps without losing important differences.</p>
    </div>
    """)
    render_html("""
    <div class="info-cards-row" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
        <div class="soft-info-card">
            <h4>1. Upload Data</h4>
            <p>Paste line-by-line records manually, upload a UTF-8 CSV file (first column), or upload a searchable PDF document up to 1,000 records.</p>
        </div>
        <div class="soft-info-card">
            <h4>2. Find Duplicates</h4>
            <p>Our local multilingual AI compares record meaning across English, Hindi, Marathi, Spanish, and mixed text while checking numbers, dates, IDs, entities, roles, and negations.</p>
        </div>
        <div class="soft-info-card">
            <h4>3. Review Results</h4>
            <p>Confirmed Duplicates are grouped clearly. Borderline pairs go to Potential Matches for human review, while factual contradictions are isolated in Critical Differences.</p>
        </div>
        <div class="soft-info-card">
            <h4>4. Download Results</h4>
            <p>Export clean CSV audit reports preserving original record numbers and full text. No records are removed or merged without your review.</p>
        </div>
    </div>
    """)


elif active_page == "About DupDetector AI":
    render_html("""
    <div class="page-hero">
        <h1>About DupDetector AI</h1>
        <p>Enterprise multilingual deduplication built around accuracy, factual conflict protection, and local-first privacy.</p>
    </div>
    """)
    st.markdown(
        f"""
        - **Supported Input Types:** Manual text (line-by-line), single UTF-8 `.csv` spreadsheet (first column), and single searchable `.pdf` document.
        - **Current Processing Limits:** Up to **{MAX_RECORDS:,} records**, **{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB** per uploaded file, and **{MAX_PDF_PAGES} PDF pages**.
        - **Matching Engine:** `paraphrase-multilingual-MiniLM-L12-v2` combined with hybrid entity, numeric, date, identifier, negation, actor-role, and event-order checks (default cutoff `0.75`).
        - **Privacy Guarantee:** Analysis runs 100% locally by default. External Google Translate integration is strictly opt-in under **Advanced Settings**.
        - **Deferred to Future Release (T-20):** Automated deduplicated dataset export with user-approved retention rules and conflict-resolution workflows.
        """
    )
