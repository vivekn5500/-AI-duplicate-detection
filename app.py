import html
import importlib
import json
import networkx as nx
import pandas as pd
import streamlit as st
import yake
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity

import upload_utils as _upload_utils_mod

# Refresh upload_utils if a long-lived Streamlit process cached an older version in sys.modules.
if (
    not hasattr(_upload_utils_mod, "parse_pdf_bytes_with_metadata")
    or not hasattr(_upload_utils_mod, "parse_csv_bytes_with_dataset")
):
    _upload_utils_mod = importlib.reload(_upload_utils_mod)

from export_utils import (
    build_analysis_summary_report,
    build_critical_differences_report,
    build_duplicate_records_report,
    build_potential_matches_report,
    dataframe_to_csv_bytes,
    generate_validated_csv_export_bundle,
)
from graph_utils import MAX_GRAPH_EDGES, MAX_GRAPH_NODES, select_graph_subgraph
from html_utils import (
    build_cluster_card_html,
    build_csv_row_card_html,
    build_graph_node_attrs,
    build_match_card_html,
    clean_html_for_markdown,
    escape_html,
)


def _format_csv_col_label(headers, col_idx, original_column_count=None):
    """Return display label for a CSV column, distinguishing ragged extra cells from empty headers."""
    raw_h = headers[col_idx] if col_idx < len(headers) else ""
    if str(raw_h).strip():
        return str(raw_h)
    if original_column_count is not None and col_idx >= int(original_column_count):
        return f"Extra field {col_idx + 1} (no header)"
    return f"Column {col_idx + 1} (empty header)"
from hybrid_matching import analyze_pair
from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer
from pipeline_utils import run_analysis_pipeline, PipelineExecutionError, classify_match_severity, compute_connected_clusters, extract_conflict_review_pairs, extract_semantic_candidate_review_pairs, extract_threshold_pairs, validate_records_for_analysis
from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    CRITICAL_DECISION_KEEP_B,
    CRITICAL_DECISION_KEEP_BOTH,
    CRITICAL_DECISION_PENDING,
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_NOT_DUPLICATES,
    GROUP_ACTION_PENDING,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_LATER,
    POTENTIAL_DECISION_REJECT,
    ReconciliationError,
    build_csv_review_plan,
    compute_review_progress,
    create_empty_review_decisions,
    ensure_review_decisions_for_run,
    get_confirmed_group_decision,
    get_critical_difference_decision,
    get_potential_match_decision,
    is_confirmed_group_resolved,
    is_critical_difference_resolved,
    is_potential_match_resolved,
    set_confirmed_group_decision,
    set_critical_difference_decision,
    set_potential_match_decision,
)
from text_utils import clean_text
from translation_utils import STATUS_SKIPPED_DISABLED, translate_records
from upload_utils import (
    MAX_PDF_PAGES,
    MAX_RECORDS,
    MAX_UPLOAD_SIZE_BYTES,
    UploadValidationError,
    parse_csv_bytes,
    parse_csv_bytes_with_dataset,
    parse_manual_records,
    parse_pdf_bytes,
    parse_pdf_bytes_with_metadata,
    read_uploaded_file_bytes,
)

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="DupDetector AI | Find & Remove Duplicate Data",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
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

_INPUT_CHOICES = ["CSV Spreadsheet", "PDF Document", "Manual Text"]
_INPUT_DISPLAY_LABELS = {
    "CSV Spreadsheet": "CSV",
    "PDF Document": "PDF",
    "Manual Text": "Text",
}


def clear_analysis_state():
    """Reset computed analysis state so failed runs do not display stale results."""
    st.session_state["embeddings"] = None
    st.session_state["similarity_matrix"] = None
    st.session_state["hybrid_matrix"] = None
    st.session_state["pair_analyses"] = {}
    st.session_state["cleaned_data"] = None
    st.session_state["original_data"] = None
    st.session_state["record_indices"] = None
    st.session_state["csv_dataset"] = None
    st.session_state["csv_review_decisions"] = create_empty_review_decisions(
        st.session_state.get("run_id", 0)
    )
    st.session_state["keywords"] = {}
    st.session_state["translation_summary"] = None
    st.session_state["_cached_graph_key"] = None
    st.session_state["_cached_graph_html"] = None


# Initialize persistent Session State keys
_DEFAULTS = {
    "run_id": 0,
    "active_page": "Find Duplicates",
    "input_channel": "CSV Spreadsheet",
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
    "csv_dataset": None,
    "csv_review_decisions": create_empty_review_decisions(0),
    "_analysis_in_progress": False,
    "keywords": {},
    "translation_summary": None,
    "_cached_graph_key": None,
    "_cached_graph_html": None,
    "_review_focus_notice": False,
}
for _key, _val in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# 3. SAFE HTML RENDERING HELPER
def render_html(html_str):
    cleaned_html = clean_html_for_markdown(html_str)
    st.markdown(cleaned_html, unsafe_allow_html=True)


# 4. DESIGN SYSTEM CSS (Slim Top Nav + Warm Off-White Canvas + Centered White Card)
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
        padding-top: 0.75rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1120px !important;
    }

    /* Hide Streamlit chrome and unused sidebar */
    header[data-testid="stHeader"],
    footer,
    div[data-testid="stDecoration"],
    section[data-testid="stSidebar"],
    div[data-testid="stSidebarCollapsedControl"],
    button[data-testid="stSidebarCollapsedControl"],
    button[data-testid="stExpandSidebarButton"] {
        display: none !important;
    }

    /* Slim Top Navigation Bar */
    .st-key-top_nav_bar {
        background-color: #FFFFFF !important;
        border: 1px solid #E6E4DD !important;
        border-radius: 14px !important;
        padding: 0.5rem 1.1rem !important;
        margin-bottom: 1.5rem !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
    }

    .brand-logo-wrap {
        display: inline-flex;
        align-items: center;
        line-height: 1;
    }

    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_brand_home div.stButton > button[kind="secondary"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0.2rem 0.3rem !important;
        color: #0F172A !important;
        font-size: 1.08rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
        min-height: 0 !important;
    }
    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_brand_home div.stButton > button[kind="secondary"]:hover {
        background: transparent !important;
        border: none !important;
        color: #1D4ED8 !important;
    }

    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_how_it_works div.stButton > button[kind="secondary"],
    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_help div.stButton > button[kind="secondary"] {
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        color: #334155 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        padding: 0.38rem 0.75rem !important;
        border-radius: 8px !important;
        min-height: 0 !important;
    }
    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_how_it_works div.stButton > button[kind="secondary"]:hover,
    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_help div.stButton > button[kind="secondary"]:hover {
        background-color: #EFF6FF !important;
        border-color: transparent !important;
        color: #1D4ED8 !important;
    }
    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_how_it_works div.stButton > button[kind="primary"],
    div[data-testid="stAppViewContainer"] .st-key-top_nav_bar .st-key-nav_help div.stButton > button[kind="primary"] {
        background-color: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        box-shadow: none !important;
        color: #1D4ED8 !important;
        font-weight: 600 !important;
        padding: 0.38rem 0.75rem !important;
        min-height: 0 !important;
    }

    div[data-testid="stPopover"] > button {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        color: #172033 !important;
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        padding: 0.38rem 0.85rem !important;
        min-height: 0 !important;
        box-shadow: none !important;
    }
    div[data-testid="stPopover"] > button:hover {
        background-color: #EFF6FF !important;
        border-color: #93C5FD !important;
        color: #1D4ED8 !important;
    }
    div[data-testid="stPopoverBody"] div.stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        background-color: transparent !important;
        border: 1px solid transparent !important;
        color: #172033 !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        padding: 0.42rem 0.65rem !important;
        border-radius: 7px !important;
        box-shadow: none !important;
    }
    div[data-testid="stPopoverBody"] div.stButton > button:hover {
        background-color: #EFF6FF !important;
        color: #1D4ED8 !important;
    }

    /* Central Hero & Upload Card */
    .hero-centered {
        text-align: center;
        max-width: 680px;
        margin: 0 auto 1.1rem auto;
    }
    .hero-centered h1 {
        font-size: 2.0rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        letter-spacing: -0.03em !important;
        line-height: 1.18 !important;
        margin: 0 0 0.35rem 0 !important;
    }
    .hero-centered p {
        font-size: 0.98rem !important;
        color: #475569 !important;
        line-height: 1.45 !important;
        margin: 0 auto !important;
    }

    .st-key-central_upload_card {
        max-width: 700px !important;
        margin: 0 auto !important;
        background-color: #FFFFFF !important;
        border: 1px solid #E5E3DC !important;
        border-radius: 16px !important;
        padding: 1.35rem 1.65rem 1.45rem 1.65rem !important;
        box-shadow: 0 6px 24px rgba(15, 23, 42, 0.05) !important;
    }
    .dropzone-intro {
        text-align: center;
        padding: 0.65rem 0.75rem 0.35rem 0.75rem;
    }
    .dropzone-intro-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #0F172A;
    }
    .dropzone-intro-sub {
        font-size: 0.84rem;
        color: #475569;
        margin-top: 0.12rem;
    }
    .dropzone-intro-meta {
        font-size: 0.77rem;
        color: #64748B;
        margin-top: 0.25rem;
    }
    .selected-file-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem 0.75rem;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        margin: 0.45rem 0 0.55rem 0;
    }
    .selected-file-main {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        font-size: 0.85rem;
        color: #0F172A;
    }
    .selected-file-meta {
        font-size: 0.79rem;
        color: #475569;
    }
    .upload-hint-line {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        font-size: 0.78rem;
        color: #64748B;
        margin: 0.25rem 0 0.55rem 0;
    }
    .minimal-trust-line {
        text-align: center;
        font-size: 0.8rem;
        color: #475569;
        margin: 0.45rem 0 0.35rem 0;
    }

    /* Input Mode Selector inside Central Card */
    .st-key-central_upload_card div.stElementContainer:has([data-testid="stRadio"]),
    .st-key-central_upload_card div[data-testid="stRadio"],
    .st-key-central_upload_card div[data-testid="stRadio"] > div {
        width: 100% !important;
        max-width: 100% !important;
    }
    .st-key-central_upload_card div[data-testid="stRadio"] [role="radiogroup"] {
        display: grid !important;
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
        width: 100% !important;
        gap: 0.45rem !important;
        background: #F4F5F7 !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 11px !important;
        padding: 0.32rem !important;
        margin-bottom: 0.35rem !important;
    }
    .st-key-central_upload_card div[data-testid="stRadio"] [role="radiogroup"] > label {
        justify-content: center !important;
        border-radius: 8px !important;
        padding: 0.52rem 0.75rem !important;
        margin: 0 !important;
        border: 1px solid transparent !important;
        transition: background-color 0.15s ease, border-color 0.15s ease !important;
    }
    .st-key-central_upload_card div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
        background: #EFF6FF !important;
        border-color: #93C5FD !important;
    }
    .st-key-central_upload_card div[data-testid="stRadio"] [role="radiogroup"] > label p {
        color: #334155 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }
    .st-key-central_upload_card div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) p {
        color: #1D4ED8 !important;
    }
    @media (max-width: 640px) {
        .st-key-central_upload_card {
            padding: 1rem 1rem 1.15rem 1rem !important;
        }
        .st-key-central_upload_card div[data-testid="stRadio"] [role="radiogroup"] {
            grid-template-columns: 1fr !important;
        }
        .hero-centered h1 {
            font-size: 1.6rem !important;
        }
    }

    /* Dropzones & Inputs */
    div[data-testid="stFileUploader"] {
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 2px dashed #93C5FD !important;
        border-radius: 12px !important;
        padding: 1.15rem 1.25rem !important;
        transition: border-color 0.15s ease, background-color 0.15s ease !important;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #1D4ED8 !important;
        background-color: #EFF6FF !important;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        color: #172033 !important;
        font-size: 0.9rem !important;
        padding: 12px 14px !important;
        line-height: 1.55 !important;
    }
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #1D4ED8 !important;
        box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.14) !important;
    }

    /* Primary & Secondary Buttons in Main Content */
    div[data-testid="stAppViewContainer"] div.stButton > button[kind="primary"],
    div[data-testid="stDownloadButton"] > button[kind="primary"],
    div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-primary"] {
        background-color: #1D4ED8 !important;
        border: 1px solid #1E40AF !important;
        border-radius: 10px !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.96rem !important;
        padding: 0.68rem 1.35rem !important;
        box-shadow: 0 2px 6px rgba(29, 78, 216, 0.22) !important;
    }
    div[data-testid="stAppViewContainer"] div.stButton > button[kind="primary"]:hover,
    div[data-testid="stDownloadButton"] > button[kind="primary"]:hover,
    div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-primary"]:hover {
        background-color: #1E3A8A !important;
        border-color: #1E3A8A !important;
    }

    div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"],
    div[data-testid="stDownloadButton"] > button[kind="secondary"],
    div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 9px !important;
        color: #1E293B !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.56rem 1.05rem !important;
        box-shadow: none !important;
    }
    div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"]:hover,
    div[data-testid="stDownloadButton"] > button[kind="secondary"]:hover,
    div[data-testid="stDownloadButton"] > button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #EFF6FF !important;
        border-color: #93C5FD !important;
        color: #1D4ED8 !important;
    }

    /* Validation & File Summary Strips */
    .file-status-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin: 0.35rem 0 0.65rem 0;
    }
    .file-status-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
    }
    .file-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-top: 0.35rem;
        font-size: 0.8rem;
        color: #475569;
    }
    .status-badge-green {
        background: #ECFDF5;
        color: #15803D;
        border: 1px solid #BBF7D0;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
    }
    .status-badge-blue {
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
    }
    .csv-limit-note {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.45;
        margin: 0.3rem 0 0.55rem 0;
    }
    .pdf-limit-note {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: 9px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        color: #92400E;
        line-height: 1.45;
        margin: 0.3rem 0 0.55rem 0;
    }
    .manual-count-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin: 0.2rem 0 0.6rem 0;
        font-size: 0.8rem;
        color: #64748B;
    }
    .preview-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin: 0.35rem 0 0.75rem 0;
    }
    .preview-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 0.4rem;
    }
    .preview-count-badge {
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
    }
    .preview-line {
        font-size: 0.82rem;
        color: #334155;
        padding: 4px 0;
        border-bottom: 1px solid #F1F5F9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .preview-line:last-child {
        border-bottom: none;
    }

    /* Secondary Page Hero */
    .page-hero {
        margin-bottom: 1rem;
    }
    .page-hero h1 {
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        letter-spacing: -0.025em !important;
        line-height: 1.2 !important;
        margin: 0 0 0.3rem 0 !important;
    }
    .page-hero p {
        font-size: 0.95rem !important;
        color: #475569 !important;
        line-height: 1.5 !important;
        margin: 0 !important;
    }

    /* Compact Results Overview Grid (T-21B.1) */
    .overview-grid {
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 0.65rem;
        margin: 0.75rem 0 0.85rem 0;
    }
    .overview-tile {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .overview-tile-accent {
        border-top: 3px solid #1D4ED8;
    }
    .overview-value {
        font-size: 1.6rem;
        font-weight: 700;
        line-height: 1.15;
        color: #0F172A;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }
    .overview-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #1E293B;
    }
    .overview-desc {
        font-size: 0.75rem;
        color: #64748B;
        line-height: 1.35;
        margin-top: 0.22rem;
    }
    .review-progress-bar-wrap {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 1rem;
    }
    .review-progress-meta {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem 1rem;
        font-size: 0.85rem;
        color: #334155;
        margin-bottom: 0.45rem;
    }
    .review-progress-track {
        width: 100%;
        height: 6px;
        background: #E8E5DC;
        border-radius: 999px;
        overflow: hidden;
    }
    .review-progress-fill {
        height: 100%;
        background: #1D4ED8;
        border-radius: 999px;
    }

    /* Results KPI Cards */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 0.9rem;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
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
    .kpi-card-green::before { background: #15803D; }
    .kpi-card-review::before { background: #B45309; }
    .kpi-card-danger::before { background: #B91C1C; }

    .kpi-value {
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.15;
        color: #0F172A;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #334155;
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
        color: #0F172A !important;
        background-color: #EFECE5 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #1D4ED8 !important;
    }

    .section-heading {
        color: #0F172A;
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

    /* CSV Side-by-Side Comparison & Review UX (T-21B.2) */
    .csv-row-card {
        padding: 0.9rem 1rem !important;
        margin-bottom: 0.6rem !important;
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
    }
    .csv-row-card-retained {
        border: 1.5px solid #15803D !important;
        background: #F7FDF9 !important;
    }
    .csv-field-row {
        padding: 0.42rem 0.5rem;
        border-bottom: 1px solid #F1F5F9;
        border-radius: 6px;
        margin-bottom: 0.15rem;
    }
    .csv-field-row:last-child {
        border-bottom: none;
        margin-bottom: 0;
    }
    .csv-field-diff {
        background: #FFFBEB;
        border-left: 3px solid #D97706;
    }
    .csv-field-label {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.76rem;
        font-weight: 600;
        color: #475569;
        margin-bottom: 0.14rem;
    }
    .csv-diff-pill {
        font-size: 0.68rem;
        font-weight: 600;
        color: #92400E;
        background: #FEF3C7;
        padding: 1px 7px;
        border-radius: 999px;
    }
    .csv-field-val {
        font-size: 0.87rem;
        line-height: 1.45;
        color: #0F172A;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .csv-cell-empty {
        color: #94A3B8;
        font-style: italic;
    }
    .csv-cell-value {
        color: #0F172A;
    }
    .group-meta-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem 1rem;
        padding-bottom: 0.55rem;
        margin-bottom: 0.6rem;
        border-bottom: 1px solid #E5E3DC;
    }
    .group-meta-sub {
        font-size: 0.84rem;
        color: #475569;
    }
    .match-why-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.75rem;
        font-size: 0.86rem;
        color: #1E293B;
        line-height: 1.45;
    }
    .tech-details {
        margin-top: 0.4rem;
        font-size: 0.81rem;
        color: #475569;
    }
    .tech-details summary {
        cursor: pointer;
        color: #1D4ED8;
        font-weight: 500;
    }
    .tech-details-body {
        margin-top: 0.35rem;
        padding-top: 0.35rem;
        border-top: 1px solid #E2E8F0;
    }
    .decision-help-text {
        font-size: 0.83rem;
        color: #475569;
        margin: -0.25rem 0 0.65rem 0;
    }
    .decision-feedback-box {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 8px;
        padding: 0.7rem 0.95rem;
        margin-top: 0.65rem;
        font-size: 0.84rem;
        color: #14532D;
        line-height: 1.5;
    }
    .decision-feedback-pending {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        color: #78350F;
    }
    .conflict-alert-box {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #B91C1C;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.75rem;
        font-size: 0.86rem;
        color: #1E293B;
        line-height: 1.5;
    }
    .conflict-item-title {
        color: #991B1B;
        font-weight: 600;
    }
    .section-status-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem 1rem;
        margin-bottom: 0.35rem;
    }
    .section-status-chip {
        font-size: 0.8rem;
        color: #334155;
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 999px;
        padding: 3px 11px;
    }
    .readiness-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
        gap: 0.65rem;
        margin-top: 0.65rem;
        padding-top: 0.65rem;
        border-top: 1px solid #E5E3DC;
    }
    .readiness-item {
        font-size: 0.83rem;
        color: #334155;
        line-height: 1.45;
    }
    .readiness-safe {
        color: #166534;
    }
    .readiness-blocked {
        color: #991B1B;
    }
    @media (max-width: 1024px) {
        .overview-grid {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
    }
    @media (max-width: 768px) {
        .group-meta-bar {
            flex-direction: column;
            align-items: flex-start;
        }
    }
    @media (max-width: 640px) {
        .overview-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    /* Cluster Cards */
    .group-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-left: 4px solid #15803D;
        border-radius: 12px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .group-title {
        font-size: 1rem;
        font-weight: 600;
        color: #0F172A;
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
        border-radius: 12px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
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
    .badge-high, .badge-medium {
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

    /* Info Grid Cards (How It Works / Help / Exports) */
    .info-cards-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.9rem;
        margin: 0.75rem 0 1rem 0;
    }
    .soft-info-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 12px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .soft-info-card h4 {
        margin: 0 0 6px 0 !important;
        font-size: 0.96rem !important;
        font-weight: 600 !important;
        color: #0F172A !important;
    }
    .soft-info-card p {
        margin: 0 !important;
        font-size: 0.86rem !important;
        color: #475569 !important;
        line-height: 1.5 !important;
    }
    @media (max-width: 780px) {
        .info-cards-grid {
            grid-template-columns: 1fr;
        }
    }

    .export-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .dl-section-heading {
        color: #0F172A;
        font-size: 1rem;
        font-weight: 600;
        margin: 1.05rem 0 0.25rem 0;
    }
    .dl-section-sub {
        color: #475569;
        font-size: 0.84rem;
        line-height: 1.45;
        margin: 0 0 0.55rem 0;
    }
    .dl-primary-card {
        background: #F8FAFF;
        border: 1.5px solid #93C5FD;
        border-left: 4px solid #1D4ED8;
        border-radius: 11px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.4rem;
    }
    .dl-primary-badge {
        display: inline-block;
        background: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 2px 9px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .dl-item-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DC;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.45rem;
    }
    .dl-card-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.35rem 0.65rem;
    }
    .dl-card-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #0F172A;
    }
    .dl-card-file {
        font-size: 0.75rem;
        color: #64748B;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .dl-card-desc {
        margin: 0.35rem 0 0 0;
        font-size: 0.84rem;
        color: #334155;
        line-height: 1.45;
    }
    .dl-card-meta {
        margin: 0.28rem 0 0 0;
        font-size: 0.78rem;
        color: #64748B;
    }

    /* Graph Legend */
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


def _format_file_size(num_bytes):
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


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


def _execute_pipeline_for_records(
    records,
    source_name,
    allow_external_translation,
    csv_dataset=None,
):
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
                source_record_indices=(
                    csv_dataset.record_row_indices if csv_dataset is not None else None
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
            st.session_state["csv_dataset"] = csv_dataset
            st.session_state["keywords"] = result["keywords"]
            st.session_state["translation_summary"] = translation_summary
            st.session_state["input_source_name"] = source_name
            st.session_state["run_id"] += 1
            st.session_state["csv_review_decisions"] = create_empty_review_decisions(
                st.session_state["run_id"]
            )
            st.session_state["_review_focus_notice"] = False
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
        "csv_dataset": st.session_state.get("csv_dataset"),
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

    st.iframe(graph_html, width="stretch", height=graph_height + 10)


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
        width="stretch",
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
                f"Borderline match above {threshold:.2f} cutoff (below 0.85 high-confidence band) — verify wording before treating as identical"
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


def _get_csv_review_decisions():
    """Return active CSV review decisions synchronized to the current run_id."""
    run_id = int(st.session_state.get("run_id", 0))
    state = ensure_review_decisions_for_run(
        st.session_state.get("csv_review_decisions"),
        run_id,
    )
    st.session_state["csv_review_decisions"] = state
    return state


def _on_csv_group_action_change(group_row_indices, action_key, one_key, multi_keys):
    state = _get_csv_review_decisions()
    action = st.session_state.get(action_key, GROUP_ACTION_PENDING)
    if action == GROUP_ACTION_KEEP_ONE:
        selected = st.session_state.get(one_key)
        kept = (selected,) if selected is not None else ()
        set_confirmed_group_decision(state, group_row_indices, GROUP_ACTION_KEEP_ONE, kept)
    elif action == GROUP_ACTION_KEEP_MULTIPLE:
        selected = [row_idx for row_idx, cb_key in multi_keys if st.session_state.get(cb_key, False)]
        set_confirmed_group_decision(state, group_row_indices, GROUP_ACTION_KEEP_MULTIPLE, selected)
    else:
        set_confirmed_group_decision(state, group_row_indices, action)


def _on_csv_keep_one_button(group_row_indices, row_idx, action_key, one_key):
    state = _get_csv_review_decisions()
    set_confirmed_group_decision(state, group_row_indices, GROUP_ACTION_KEEP_ONE, (row_idx,))
    st.session_state[action_key] = GROUP_ACTION_KEEP_ONE
    st.session_state[one_key] = row_idx


def _on_csv_group_one_select(group_row_indices, one_key):
    state = _get_csv_review_decisions()
    selected = st.session_state.get(one_key)
    kept = (selected,) if selected is not None else ()
    set_confirmed_group_decision(state, group_row_indices, GROUP_ACTION_KEEP_ONE, kept)


def _on_csv_group_multi_change(group_row_indices, multi_keys):
    state = _get_csv_review_decisions()
    selected = [row_idx for row_idx, cb_key in multi_keys if st.session_state.get(cb_key, False)]
    set_confirmed_group_decision(state, group_row_indices, GROUP_ACTION_KEEP_MULTIPLE, selected)


def _on_csv_potential_change(row_idx_a, row_idx_b, pot_key, pot_keep_key):
    state = _get_csv_review_decisions()
    decision = st.session_state.get(pot_key, POTENTIAL_DECISION_LATER)
    kept = ()
    if decision == POTENTIAL_DECISION_CONFIRM:
        keep_choice = st.session_state.get(pot_keep_key, "undecided")
        if keep_choice == "keep_a":
            kept = (row_idx_a,)
        elif keep_choice == "keep_b":
            kept = (row_idx_b,)
        elif keep_choice == "keep_both":
            kept = (row_idx_a, row_idx_b)
    set_potential_match_decision(state, row_idx_a, row_idx_b, decision, kept)


def _on_csv_critical_change(row_idx_a, row_idx_b, crit_key):
    state = _get_csv_review_decisions()
    decision = st.session_state.get(crit_key, CRITICAL_DECISION_PENDING)
    set_critical_difference_decision(state, row_idx_a, row_idx_b, decision)


def _format_group_status_label(decision_entry, row_number_by_idx):
    action = decision_entry["action"]
    kept = decision_entry["kept_row_indices"]
    if action == GROUP_ACTION_KEEP_ONE and len(kept) == 1:
        return "badge-high", f"Resolved: Keep Record #{row_number_by_idx[kept[0]]}"
    if action == GROUP_ACTION_KEEP_MULTIPLE and kept:
        nums = ", ".join(f"#{row_number_by_idx[idx]}" for idx in kept)
        return "badge-high", f"Resolved: Keep Records {nums}"
    if action == GROUP_ACTION_KEEP_ALL:
        return "badge-high", "Resolved: Keep All Records"
    if action == GROUP_ACTION_NOT_DUPLICATES:
        return "badge-high", "Resolved: Not Duplicates"
    return "badge-review", "Decision pending"


def _compute_group_differing_columns(rows, column_count):
    """Return column indices where cell values differ across rows in a duplicate group."""
    if len(rows) <= 1 or column_count <= 0:
        return frozenset()
    differing = set()
    for col_idx in range(column_count):
        vals = {
            row.cells[col_idx] if col_idx < len(row.cells) else ""
            for row in rows
        }
        if len(vals) > 1:
            differing.add(col_idx)
    return frozenset(differing)


def _build_group_match_explanation(grp, headers, differing_cols, original_column_count=None):
    """Build plain-language match summary, difference summary, and technical lines from analysis data."""
    first_col_texts = {row.matching_text for row in grp.rows}
    all_signals = []
    for pd_item in grp.pair_details:
        for sig in pd_item.detected_signals:
            sig_str = (
                f"{sig.get('signal_type', 'difference')}: "
                f"{sig.get('detail_a', '')} vs {sig.get('detail_b', '')}"
            )
            if sig_str not in all_signals:
                all_signals.append(sig_str)

    if len(first_col_texts) <= 1:
        plain_summary = "These records have identical text in the first column."
    elif all_signals:
        plain_summary = "These records contain very similar descriptions, with minor differences noted in the compared text."
    elif grp.max_hybrid_score >= 0.90 or grp.max_semantic_score >= 0.90:
        plain_summary = "These records contain very similar descriptions."
    else:
        plain_summary = "These records contain similar descriptions above the matching cutoff."

    diff_col_names = [
        _format_csv_col_label(
            headers,
            col_idx,
            original_column_count=original_column_count,
        )
        for col_idx in sorted(differing_cols)
    ]

    technical_lines = [
        f"Record #{pd_item.record_number_a} vs Record #{pd_item.record_number_b}: "
        f"Hybrid Score {pd_item.hybrid_score:.2f} | Cosine Similarity {pd_item.semantic_score:.2f} — {pd_item.explanation}"
        for pd_item in grp.pair_details
    ]
    return plain_summary, all_signals, diff_col_names, technical_lines


_SIGNAL_EXPLANATION_MAP = {
    "identifier_difference": (
        "Different identifiers",
        "Different IDs or reference numbers often indicate separate transactions or accounts.",
    ),
    "date_difference": (
        "Different dates",
        "Different dates or time periods may refer to distinct events, filings, or renewals.",
    ),
    "numeric_difference": (
        "Different numbers or amounts",
        "Different amounts or quantities can represent separate invoices, payments, or line items.",
    ),
    "entity_difference": (
        "Different names or entities",
        "Different people, organizations, or named entities suggest distinct records.",
    ),
    "negation_polarity_difference": (
        "Opposite meaning or negation",
        "A negation or status difference reverses the meaning between these records.",
    ),
    "relationship_role_difference": (
        "Different actors or roles",
        "Parties appear in different roles or directions between the two records.",
    ),
    "event_order_difference": (
        "Different event order",
        "The sequence of described events differs between the two records.",
    ),
}


def _describe_critical_signals(item):
    """Build plain-language conflict items and technical breakdown from real detected signals."""
    conflict_bullets = []
    tech_lines = []
    for sig in item.detected_signals:
        sig_type = str(sig.get("signal_type", "difference"))
        det_a = str(sig.get("detail_a", "")).strip()
        det_b = str(sig.get("detail_b", "")).strip()
        raw_expl = str(sig.get("explanation", "")).strip()

        label, default_why = _SIGNAL_EXPLANATION_MAP.get(
            sig_type,
            ("Important difference", "Key details differ between these otherwise similar records."),
        )
        values_part = f"{det_a} vs {det_b}" if (det_a or det_b) else ""
        why_text = raw_expl if raw_expl else default_why
        conflict_bullets.append((label, values_part, why_text))
        tech_lines.append(
            f"{sig_type}: {det_a} != {det_b}" if (det_a or det_b) else sig_type
        )

    if not conflict_bullets:
        fallback_reason = " | ".join(item.risk_flags) if item.risk_flags else "Conflicting key details detected"
        conflict_bullets.append(
            (
                "Detected conflict",
                fallback_reason,
                "Important differences prevent these records from being combined safely without review.",
            )
        )
        tech_lines.append(fallback_reason)

    return conflict_bullets, tech_lines


def _format_section_status(resolved_count, total_count, item_noun):
    """Return (status_label, counts_text, badge_class) using actual section progress."""
    if total_count <= 0:
        return "No items to review", f"0 {item_noun}s", "badge-low"
    pending_count = total_count - resolved_count
    if resolved_count <= 0:
        return "Not started", f"0 completed · {pending_count} pending", "badge-review"
    if resolved_count < total_count:
        return "In progress", f"{resolved_count} completed · {pending_count} pending", "badge-review"
    return "Completed", f"{total_count} completed · 0 pending", "badge-high"


def _render_decision_feedback_box(
    resolved,
    action_label="",
    affected_nums="",
    retained_nums="",
    excluded_nums="",
    outcome_text="",
    pending_message="",
):
    """Render shared concise decision feedback across all CSV review sections."""
    if not resolved:
        render_html(
            f'<div class="decision-feedback-box decision-feedback-pending">{escape_html(pending_message)}</div>'
        )
        return

    affected_line = (
        f"<div><strong>Records affected:</strong> Records {escape_html(affected_nums)}</div>"
        if affected_nums
        else ""
    )
    if excluded_nums:
        exclusion_line = (
            f"<div><strong>Listed as excluded:</strong> Records {escape_html(excluded_nums)} "
            f"(not permanently deleted &mdash; available in the Excluded Records report).</div>"
        )
    else:
        exclusion_line = "<div><strong>Listed as excluded:</strong> None (all affected records retained).</div>"

    outcome_line = (
        f"<div><strong>Outcome:</strong> {escape_html(outcome_text)}</div>"
        if outcome_text
        else ""
    )

    render_html(
        f"""
        <div class="decision-feedback-box">
            <div><strong>Saved decision:</strong> {escape_html(action_label)}</div>
            {affected_line}
            <div><strong>Selected for retention:</strong> Records {escape_html(retained_nums)}</div>
            {exclusion_line}
            {outcome_line}
            <div style="margin-top:0.2rem; font-size:0.78rem; opacity:0.9;">You can change this decision at any time before final export.</div>
        </div>
        """
    )


def _render_group_decision_feedback(decision, grp, row_number_by_idx, resolved):
    """Render concise decision feedback for a confirmed duplicate group."""
    action = decision["action"]
    kept_indices = tuple(decision["kept_row_indices"])
    all_indices = tuple(row.row_index for row in grp.rows)
    affected_nums = ", ".join(f"#{row_number_by_idx[idx]}" for idx in all_indices)

    if not resolved:
        msg = (
            "No decision saved yet. All records in this group remain retained by default "
            "unless you choose to exclude duplicates."
        )
        if action in (GROUP_ACTION_KEEP_ONE, GROUP_ACTION_KEEP_MULTIPLE):
            msg = (
                "Selection incomplete — choose which record(s) to keep above to save this decision. "
                "Until then, all records remain retained by default."
            )
        _render_decision_feedback_box(resolved=False, pending_message=msg)
        return

    retained_nums = ", ".join(f"#{row_number_by_idx[idx]}" for idx in kept_indices)
    excluded_indices = [idx for idx in all_indices if idx not in kept_indices]
    excluded_nums = ", ".join(f"#{row_number_by_idx[idx]}" for idx in excluded_indices)
    action_text_map = {
        GROUP_ACTION_KEEP_ONE: "Keep one record",
        GROUP_ACTION_KEEP_MULTIPLE: "Keep multiple records",
        GROUP_ACTION_KEEP_ALL: "Keep all records",
        GROUP_ACTION_NOT_DUPLICATES: "These are not duplicates",
    }
    outcome_map = {
        GROUP_ACTION_KEEP_ONE: "Only the chosen record stays in the cleaned dataset; remaining record(s) are listed in Excluded Records.",
        GROUP_ACTION_KEEP_MULTIPLE: "Your selected records stay in the cleaned dataset; unselected record(s) are listed in Excluded Records.",
        GROUP_ACTION_KEEP_ALL: "Every record in this duplicate group is retained in your cleaned dataset.",
        GROUP_ACTION_NOT_DUPLICATES: "Records are treated as distinct items and all remain retained in your cleaned dataset.",
    }
    _render_decision_feedback_box(
        resolved=True,
        action_label=action_text_map.get(action, action),
        affected_nums=affected_nums,
        retained_nums=retained_nums,
        excluded_nums=excluded_nums,
        outcome_text=outcome_map.get(action, ""),
    )


def _render_csv_side_by_side_rows(
    rows,
    headers,
    row_status_fn=None,
    action_button_fn=None,
    differing_col_indices=None,
    is_retained_fn=None,
    original_column_count=None,
):
    """Render complete original CSV rows side by side in columns (up to 3 per row)."""
    for start in range(0, len(rows), 3):
        chunk = rows[start : start + 3]
        cols = st.columns(len(chunk), gap="medium")
        for col, row in zip(cols, chunk):
            with col:
                status_text, badge_class = (
                    row_status_fn(row)
                    if row_status_fn is not None
                    else (None, "badge-low")
                )
                retained_flag = bool(is_retained_fn(row)) if is_retained_fn is not None else False
                render_html(
                    build_csv_row_card_html(
                        row,
                        headers,
                        status_text=status_text,
                        badge_class=badge_class,
                        differing_col_indices=differing_col_indices,
                        is_retained=retained_flag,
                        original_column_count=original_column_count,
                    )
                )
                if action_button_fn is not None:
                    action_button_fn(row)


def _render_csv_review_workflow(ctx):
    """Render T-21B.1 overview, 5-section navigation, T-20B review UI, and T-20C exports."""
    csv_dataset = ctx["csv_dataset"]
    decisions_state = _get_csv_review_decisions()
    run_id = int(st.session_state.get("run_id", 0))

    review_plan = build_csv_review_plan(
        csv_dataset=csv_dataset,
        record_indices=ctx["record_indices"],
        groups=ctx["groups"],
        raw_similarity_matrix=ctx["raw_similarity_matrix"],
        similarity_matrix=ctx["similarity_matrix"],
        pair_analyses=ctx["pair_analyses"],
        candidate_review_pairs=ctx["candidate_review_pairs"],
        blocked_review_pairs=ctx["blocked_review_pairs"],
        item_keywords=ctx["item_keywords"],
    )
    progress = compute_review_progress(review_plan, decisions_state)
    row_number_by_idx = {row.row_index: row.record_number for row in csv_dataset.rows}

    confirmed_group_count = len(review_plan.confirmed_groups)
    confirmed_record_count = len(review_plan.confirmed_row_indices)
    unique_record_count = len(review_plan.unique_row_indices)
    potential_pair_count = len(review_plan.potential_matches)
    critical_alert_count = len(review_plan.critical_differences)
    unanalyzed_count = len(review_plan.unanalyzed_row_indices)

    if csv_dataset.has_extra_columns:
        total_records_subtext = (
            f"{csv_dataset.original_column_count} header col(s) &middot; "
            f"+{csv_dataset.extra_column_count} extra field col(s) preserved"
        )
    else:
        total_records_subtext = f"{csv_dataset.column_count} column(s) preserved unchanged"
    if unanalyzed_count > 0:
        total_records_subtext = (
            f"{csv_dataset.total_rows - unanalyzed_count} with text to compare "
            f"&middot; {unanalyzed_count} blank first cell"
        )

    groups_subtext = (
        f"{confirmed_record_count} record(s) across {confirmed_group_count} group(s)"
        if confirmed_group_count > 0
        else "0 individual records in duplicate groups"
    )

    if progress.total_decisions_required > 0:
        progress_pct = int(round((progress.resolved_decisions / progress.total_decisions_required) * 100))
        progress_status_line = (
            f"{progress.resolved_decisions} of {progress.total_decisions_required} item(s) decided "
            f"&middot; {progress.remaining_decisions} pending"
        )
    else:
        progress_pct = 100
        progress_status_line = "No items to review"

    try:
        export_bundle = generate_validated_csv_export_bundle(
            csv_dataset=csv_dataset,
            review_plan=review_plan,
            decisions_state=decisions_state,
            total_matches=len(ctx["detailed_pairs"]),
            threshold=ctx["threshold"],
            source_name=ctx["source_name"],
            external_translation_enabled=bool(st.session_state.get("allow_external_translation", False)),
        )
        export_error = None
    except (ReconciliationError, ValueError) as exc:
        export_bundle = None
        export_error = exc

    if progress.total_decisions_required == 0:
        review_status_summary = (
            f"<strong>Review Complete:</strong> No duplicate groups, borderline matches, or critical differences "
            f"were found across all <strong>{csv_dataset.total_rows}</strong> original CSV row(s)."
        )
    elif progress.remaining_decisions == 0:
        review_status_summary = (
            f"<strong>All Decisions Complete:</strong> Resolved <strong>{progress.resolved_decisions} of {progress.total_decisions_required}</strong> "
            f"item(s) ({progress.resolved_groups}/{progress.total_groups} duplicate group(s), "
            f"{progress.resolved_potential_matches}/{progress.total_potential_matches} potential match(es), "
            f"{progress.resolved_critical_differences}/{progress.total_critical_differences} critical difference(s))."
        )
    else:
        review_status_summary = (
            f"<strong>Review Progress:</strong> <strong>{progress.resolved_groups} of {progress.total_groups}</strong> duplicate group(s) resolved "
            f"&middot; <strong>{progress.remaining_decisions}</strong> total decision(s) remaining "
            f"({progress.resolved_decisions} of {progress.total_decisions_required} completed)."
        )

    if export_error is not None:
        safety_status_html = (
            f'<div class="readiness-item readiness-blocked">'
            f'<strong>Data Safety Status: Verification failed (downloads blocked)</strong><br/>'
            f'{escape_html(str(export_error))} Resolved and unresolved items cannot be downloaded until reconciliation passes.'
            f'</div>'
        )
    else:
        rec = export_bundle.reconciliation
        pending_ready_note = (
            " Downloads are available now even while some decisions remain pending."
            if progress.remaining_decisions > 0
            else " All records are verified and ready to download."
        )
        safety_status_html = (
            f'<div class="readiness-item readiness-safe">'
            f'<strong>Data Safety Status: Reconciled &amp; ready to download</strong><br/>'
            f'Every original record ({rec.original_count}) has one valid disposition: '
            f'{rec.retained_count} retained + {rec.excluded_count} excluded.{pending_ready_note}'
            f'</div>'
        )

    render_html(
        f"""
        <div class="overview-grid">
            <div class="overview-tile overview-tile-accent">
                <div class="overview-value">{csv_dataset.total_rows}</div>
                <div class="overview-label">Total Original Records</div>
                <div class="overview-desc">{total_records_subtext}</div>
            </div>
            <div class="overview-tile">
                <div class="overview-value">{confirmed_group_count}</div>
                <div class="overview-label">Confirmed Duplicate Groups</div>
                <div class="overview-desc">{groups_subtext}</div>
            </div>
            <div class="overview-tile">
                <div class="overview-value">{unique_record_count}</div>
                <div class="overview-label">Unique Records</div>
                <div class="overview-desc">Without a confirmed duplicate match</div>
            </div>
            <div class="overview-tile">
                <div class="overview-value">{potential_pair_count}</div>
                <div class="overview-label">Potential Matches</div>
                <div class="overview-desc">Similar record pair(s) to confirm</div>
            </div>
            <div class="overview-tile">
                <div class="overview-value">{critical_alert_count}</div>
                <div class="overview-label">Critical Differences</div>
                <div class="overview-desc">Pair alert(s) with conflicting values</div>
            </div>
            <div class="overview-tile overview-tile-accent">
                <div class="overview-value">{progress.remaining_decisions}</div>
                <div class="overview-label">Pending Decisions</div>
                <div class="overview-desc">{progress.resolved_decisions} of {progress.total_decisions_required} item(s) completed</div>
            </div>
        </div>
        <div class="review-progress-bar-wrap">
            <div class="review-progress-meta">
                <span>
                    <strong>Items requiring a decision:</strong> {progress.total_decisions_required}
                    ({progress.total_groups} duplicate group(s), {progress.total_potential_matches} potential-match pair(s), {progress.total_critical_differences} critical-difference alert(s))
                    &middot; <strong>Completed:</strong> {progress.resolved_decisions}
                    &middot; <strong>Pending:</strong> {progress.remaining_decisions}
                </span>
                <span><strong>{progress_pct}%</strong> ({progress_status_line})</span>
            </div>
            <div class="review-progress-track">
                <div class="review-progress-fill" style="width: {progress_pct}%;"></div>
            </div>
            <div class="readiness-grid">
                <div class="readiness-item">
                    {review_status_summary}<br/>
                    <span style="color:#64748B;">Unreviewed records are kept in your cleaned dataset by default (unresolved duplicate groups, potential matches, and critical differences retain all their records).</span>
                </div>
                {safety_status_html}
            </div>
        </div>
        """
    )

    tab_confirmed, tab_unique, tab_potential, tab_critical, tab_downloads = st.tabs([
        f"Confirmed Duplicates ({confirmed_group_count})",
        f"Unique Records ({unique_record_count})",
        f"Potential Matches ({potential_pair_count})",
        f"Critical Differences ({critical_alert_count})",
        "Downloads (8)",
    ])

    conf_status_lbl, conf_status_det, conf_status_cls = _format_section_status(
        progress.resolved_groups,
        progress.total_groups,
        "group",
    )
    pot_status_lbl, pot_status_det, pot_status_cls = _format_section_status(
        progress.resolved_potential_matches,
        progress.total_potential_matches,
        "pair",
    )
    crit_status_lbl, crit_status_det, crit_status_cls = _format_section_status(
        progress.resolved_critical_differences,
        progress.total_critical_differences,
        "alert",
    )

    with tab_confirmed:
        render_html(
            f"""
            <div class="section-status-row">
                <h3 class='section-heading' style='margin:0;'>Confirmed Duplicates</h3>
                <span class="section-status-chip">
                    <span class="match-badge {conf_status_cls}" style="margin-right:6px;">{escape_html(conf_status_lbl)}</span>
                    {escape_html(conf_status_det)}
                </span>
            </div>
            <p class='section-desc'>Records identified as duplicates by the matching system. Unresolved groups keep all their records by default.</p>
            """
        )
        if not review_plan.confirmed_groups:
            st.info("No confirmed duplicate groups were found in this CSV upload.")
        else:
            group_action_labels = {
                GROUP_ACTION_PENDING: "Undecided (keep all for now)",
                GROUP_ACTION_KEEP_ONE: "Keep one record",
                GROUP_ACTION_KEEP_MULTIPLE: "Keep multiple records",
                GROUP_ACTION_KEEP_ALL: "Keep all records",
                GROUP_ACTION_NOT_DUPLICATES: "These are not duplicates",
            }
            group_action_descriptions = {
                GROUP_ACTION_PENDING: "No decision saved yet. All records in this group stay retained by default.",
                GROUP_ACTION_KEEP_ONE: "Choose the version you want to retain. Other records will be listed separately as excluded.",
                GROUP_ACTION_KEEP_MULTIPLE: "Retain the selected records. Unselected records will be listed separately as excluded.",
                GROUP_ACTION_KEEP_ALL: "Keep every record in this group.",
                GROUP_ACTION_NOT_DUPLICATES: "Keep all records separately.",
            }
            group_action_options = list(group_action_labels.keys())

            first_pending_group_num = next(
                (
                    g.group_number
                    for g in review_plan.confirmed_groups
                    if not is_confirmed_group_resolved(
                        get_confirmed_group_decision(decisions_state, g.row_indices)
                    )
                ),
                review_plan.confirmed_groups[0].group_number,
            )

            if len(review_plan.confirmed_groups) > 1:
                st.caption(
                    f"Showing {len(review_plan.confirmed_groups)} duplicate groups. "
                    "Open one group at a time to compare complete original records and save your decision."
                )

            for grp in review_plan.confirmed_groups:
                decision = get_confirmed_group_decision(decisions_state, grp.row_indices)
                resolved = is_confirmed_group_resolved(decision)
                status_badge_cls, status_text = _format_group_status_label(
                    decision,
                    row_number_by_idx,
                )
                key_suffix = "_".join(str(idx) for idx in grp.row_indices)
                action_key = f"_rev_grp_action_{run_id}_{key_suffix}"
                one_key = f"_rev_grp_one_{run_id}_{key_suffix}"
                multi_keys = [
                    (row.row_index, f"_rev_grp_multi_{run_id}_{key_suffix}_{row.row_index}")
                    for row in grp.rows
                ]

                if action_key not in st.session_state:
                    st.session_state[action_key] = decision["action"]
                if one_key not in st.session_state:
                    st.session_state[one_key] = (
                        decision["kept_row_indices"][0]
                        if decision["action"] == GROUP_ACTION_KEEP_ONE
                        and len(decision["kept_row_indices"]) == 1
                        else None
                    )
                for row_idx, cb_key in multi_keys:
                    if cb_key not in st.session_state:
                        st.session_state[cb_key] = (
                            decision["action"] == GROUP_ACTION_KEEP_MULTIPLE
                            and row_idx in decision["kept_row_indices"]
                        )

                record_nums_str = ", ".join(f"#{r.record_number}" for r in grp.rows)
                if grp.pair_details:
                    if abs(grp.min_hybrid_score - grp.max_hybrid_score) < 0.005:
                        similarity_label = f"{grp.max_hybrid_score:.0%} similarity"
                    else:
                        similarity_label = (
                            f"{grp.min_hybrid_score:.0%}\u2013{grp.max_hybrid_score:.0%} similarity"
                        )
                    expander_sim = f" \u00b7 {similarity_label}"
                else:
                    similarity_label = "No pair score"
                    expander_sim = ""

                expander_title = (
                    f"Duplicate Group #{grp.group_number} ({len(grp.rows)} records) "
                    f"\u00b7 Original records {record_nums_str} "
                    f"\u00b7 {status_text}{expander_sim}"
                )

                with st.expander(
                    expander_title,
                    expanded=(grp.group_number == first_pending_group_num),
                ):
                    render_html(
                        f"""
                        <div class="group-meta-bar">
                            <div>
                                <strong style="font-size:1rem; color:#0F172A;">Duplicate Group #{grp.group_number} ({len(grp.rows)} records)</strong>
                                <div class="group-meta-sub">Original records {escape_html(record_nums_str)} &middot; {escape_html(similarity_label)}</div>
                            </div>
                            <span class="match-badge {escape_html(status_badge_cls)}">{escape_html(status_text)}</span>
                        </div>
                        """
                    )

                    differing_cols = _compute_group_differing_columns(
                        grp.rows,
                        csv_dataset.column_count,
                    )
                    plain_why, signal_notes, diff_col_names, tech_lines = _build_group_match_explanation(
                        grp,
                        csv_dataset.headers,
                        differing_cols,
                        original_column_count=csv_dataset.original_column_count,
                    )
                    diff_summary_html = (
                        f'<div style="margin-top:0.25rem; color:#475569;"><strong>Differing columns:</strong> {escape_html(", ".join(diff_col_names))}</div>'
                        if diff_col_names
                        else '<div style="margin-top:0.25rem; color:#475569;">All columns across these records have matching values.</div>'
                    )
                    signals_html = (
                        "".join(
                            f'<div style="margin-top:0.2rem; color:#92400E;">Detected text difference: {escape_html(s)}</div>'
                            for s in signal_notes
                        )
                    )
                    tech_html = (
                        "".join(f"<div>{escape_html(line)}</div>" for line in tech_lines)
                        if tech_lines
                        else "<div>No pairwise similarity details recorded.</div>"
                    )
                    render_html(
                        f"""
                        <div class="match-why-box">
                            <div><strong>Why these records were matched:</strong> {escape_html(plain_why)}</div>
                            {diff_summary_html}
                            {signals_html}
                            <details class="tech-details">
                                <summary>Technical match details</summary>
                                <div class="tech-details-body">{tech_html}</div>
                            </details>
                        </div>
                        """
                    )

                    def _row_status(row, _dec=decision, _res=resolved):
                        act = _dec["action"]
                        kept = _dec["kept_row_indices"]
                        if act == GROUP_ACTION_KEEP_ALL or act == GROUP_ACTION_NOT_DUPLICATES:
                            return "Retained", "badge-high"
                        if act in (GROUP_ACTION_KEEP_ONE, GROUP_ACTION_KEEP_MULTIPLE) and _res:
                            if row.row_index in kept:
                                return "Selected to retain", "badge-high"
                            return "Excluded", "badge-low"
                        return "Decision pending", "badge-review"

                    def _is_retained(row, _dec=decision, _res=resolved):
                        act = _dec["action"]
                        kept = _dec["kept_row_indices"]
                        if not _res:
                            return False
                        return (
                            act in (GROUP_ACTION_KEEP_ALL, GROUP_ACTION_NOT_DUPLICATES)
                            or row.row_index in kept
                        )

                    def _row_button(row, _grp=grp, _ak=action_key, _ok=one_key):
                        st.button(
                            f"Keep this record (#{row.record_number})",
                            key=f"_rev_btn_keep_{run_id}_{key_suffix}_{row.row_index}",
                            type="secondary",
                            width="stretch",
                            on_click=_on_csv_keep_one_button,
                            args=(_grp.row_indices, row.row_index, _ak, _ok),
                        )

                    _render_csv_side_by_side_rows(
                        grp.rows,
                        csv_dataset.headers,
                        row_status_fn=_row_status,
                        action_button_fn=_row_button,
                        differing_col_indices=differing_cols,
                        is_retained_fn=_is_retained,
                        original_column_count=csv_dataset.original_column_count,
                    )

                    st.radio(
                        f"Decision for Duplicate Group #{grp.group_number}",
                        options=group_action_options,
                        format_func=lambda opt, _gal=group_action_labels: _gal[opt],
                        key=action_key,
                        horizontal=True,
                        on_change=_on_csv_group_action_change,
                        args=(grp.row_indices, action_key, one_key, multi_keys),
                    )
                    selected_action = st.session_state.get(action_key, decision["action"])
                    render_html(
                        f'<div class="decision-help-text">{escape_html(group_action_descriptions.get(selected_action, ""))}</div>'
                    )

                    if selected_action == GROUP_ACTION_KEEP_ONE:
                        st.radio(
                            f"Select the one record to keep in Group #{grp.group_number}",
                            options=[row.row_index for row in grp.rows],
                            index=None,
                            format_func=lambda r_idx, _rm=row_number_by_idx: f"Record #{_rm[r_idx]}",
                            key=one_key,
                            horizontal=True,
                            on_change=_on_csv_group_one_select,
                            args=(grp.row_indices, one_key),
                        )
                    elif selected_action == GROUP_ACTION_KEEP_MULTIPLE:
                        st.caption("Select the records you want to retain in this group:")
                        cb_cols = st.columns(min(len(grp.rows), 4), gap="small")
                        for idx_pos, (row, (_, cb_key)) in enumerate(zip(grp.rows, multi_keys)):
                            with cb_cols[idx_pos % len(cb_cols)]:
                                st.checkbox(
                                    f"Keep Record #{row.record_number}",
                                    key=cb_key,
                                    on_change=_on_csv_group_multi_change,
                                    args=(grp.row_indices, multi_keys),
                                )

                    _render_group_decision_feedback(
                        decision,
                        grp,
                        row_number_by_idx,
                        resolved,
                    )

    with tab_unique:
        render_html("<h3 class='section-heading'>Unique Records</h3>")
        render_html(
            "<p class='section-desc'>Records without a confirmed duplicate match. These original CSV rows are retained by default.</p>"
        )
        if not review_plan.unique_row_indices:
            st.info("Every row in this CSV appeared in a duplicate group or review item.")
        else:
            if review_plan.analyzed_unique_row_indices:
                unique_rows = [
                    csv_dataset.row_for_row_index(idx)
                    for idx in review_plan.analyzed_unique_row_indices
                ]
                _render_csv_side_by_side_rows(
                    unique_rows,
                    csv_dataset.headers,
                    row_status_fn=lambda _r: ("Retained by default", "badge-high"),
                    original_column_count=csv_dataset.original_column_count,
                )
            if review_plan.unanalyzed_row_indices:
                st.caption(
                    "Original CSV rows with empty or non-text first-column values (preserved and retained by default):"
                )
                skipped_rows = [
                    csv_dataset.row_for_row_index(idx)
                    for idx in review_plan.unanalyzed_row_indices
                ]
                _render_csv_side_by_side_rows(
                    skipped_rows,
                    csv_dataset.headers,
                    row_status_fn=lambda _r: ("Retained by default", "badge-low"),
                    original_column_count=csv_dataset.original_column_count,
                )

    with tab_potential:
        render_html(
            f"""
            <div class="section-status-row">
                <h3 class='section-heading' style='margin:0;'>Potential Matches</h3>
                <span class="section-status-chip">
                    <span class="match-badge {pot_status_cls}" style="margin-right:6px;">{escape_html(pot_status_lbl)}</span>
                    {escape_html(pot_status_det)}
                </span>
            </div>
            <p class='section-desc'>Records that look similar but need your confirmation. Unresolved and rejected pairs keep both records retained safely.</p>
            """
        )
        if not review_plan.potential_matches:
            st.info("No borderline potential matches requiring review were detected.")
        else:
            pot_labels = {
                POTENTIAL_DECISION_LATER: "Leave for later",
                POTENTIAL_DECISION_CONFIRM: "Confirm as duplicates",
                POTENTIAL_DECISION_REJECT: "Reject the match",
            }
            pot_descriptions = {
                POTENTIAL_DECISION_LATER: "No decision saved yet. Both records stay retained and ungrouped.",
                POTENTIAL_DECISION_CONFIRM: "Confirm that these represent the same item, then choose which record to keep.",
                POTENTIAL_DECISION_REJECT: "Treat these as distinct records and keep both.",
            }
            pot_options = list(pot_labels.keys())
            first_pending_pot = next(
                (
                    item.review_number
                    for item in review_plan.potential_matches
                    if not is_potential_match_resolved(
                        get_potential_match_decision(
                            decisions_state,
                            item.row_index_a,
                            item.row_index_b,
                        )
                    )
                ),
                review_plan.potential_matches[0].review_number,
            )

            if len(review_plan.potential_matches) > 1:
                st.caption(
                    f"Showing {len(review_plan.potential_matches)} potential matches. "
                    "Review one pair at a time to confirm or reject the match."
                )

            for item in review_plan.potential_matches:
                pot_dec = get_potential_match_decision(
                    decisions_state,
                    item.row_index_a,
                    item.row_index_b,
                )
                pot_resolved = is_potential_match_resolved(pot_dec)
                pot_key = f"_rev_pot_{run_id}_{item.row_index_a}_{item.row_index_b}"
                pot_keep_key = f"_rev_pot_keep_{run_id}_{item.row_index_a}_{item.row_index_b}"

                if pot_key not in st.session_state:
                    st.session_state[pot_key] = pot_dec["decision"]
                if pot_keep_key not in st.session_state:
                    kept_p = pot_dec["kept_row_indices"]
                    if kept_p == (item.row_index_a,):
                        st.session_state[pot_keep_key] = "keep_a"
                    elif kept_p == (item.row_index_b,):
                        st.session_state[pot_keep_key] = "keep_b"
                    elif kept_p == (item.row_index_a, item.row_index_b):
                        st.session_state[pot_keep_key] = "keep_both"
                    else:
                        st.session_state[pot_keep_key] = "undecided"

                kept_indices_p = pot_dec["kept_row_indices"]
                if pot_dec["decision"] == POTENTIAL_DECISION_CONFIRM:
                    if kept_indices_p == (item.row_index_a,):
                        badge_txt = f"Resolved: Keep Record #{item.row_a.record_number}"
                    elif kept_indices_p == (item.row_index_b,):
                        badge_txt = f"Resolved: Keep Record #{item.row_b.record_number}"
                    elif kept_indices_p == (item.row_index_a, item.row_index_b):
                        badge_txt = "Confirmed: Keep Both Records"
                    else:
                        badge_txt = "Confirmed — Choose Record to Keep"
                    badge_cls = "badge-high"
                elif pot_dec["decision"] == POTENTIAL_DECISION_REJECT:
                    badge_txt = "Rejected (Not Duplicates)"
                    badge_cls = "badge-high"
                else:
                    badge_txt = "Decision pending"
                    badge_cls = "badge-review"

                pot_sim_label = f"{item.hybrid_score:.0%} similarity"
                expander_title = (
                    f"Potential Match #{item.review_number} · Records #{item.row_a.record_number} & #{item.row_b.record_number} "
                    f"· {badge_txt} · {pot_sim_label}"
                )

                with st.expander(
                    expander_title,
                    expanded=(item.review_number == first_pending_pot),
                ):
                    render_html(
                        f"""
                        <div class="group-meta-bar">
                            <div>
                                <strong style="font-size:0.98rem; color:#0F172A;">Potential Match #{item.review_number}: Record #{item.row_a.record_number} &harr; Record #{item.row_b.record_number}</strong>
                                <div class="group-meta-sub">{escape_html(pot_sim_label)}</div>
                            </div>
                            <span class="match-badge {badge_cls}">{escape_html(badge_txt)}</span>
                        </div>
                        """
                    )

                    pot_diff_cols = _compute_group_differing_columns(
                        [item.row_a, item.row_b],
                        csv_dataset.column_count,
                    )
                    pot_diff_names = [
                        _format_csv_col_label(
                            csv_dataset.headers,
                            c,
                            original_column_count=csv_dataset.original_column_count,
                        )
                        for c in sorted(pot_diff_cols)
                    ]
                    pot_diff_html = (
                        f'<div style="margin-top:0.25rem; color:#475569;"><strong>Differing columns:</strong> {escape_html(", ".join(pot_diff_names))}</div>'
                        if pot_diff_names
                        else '<div style="margin-top:0.25rem; color:#475569;">All columns across these records have matching values.</div>'
                    )
                    render_html(
                        f"""
                        <div class="match-why-box">
                            <div><strong>Why this pair needs review:</strong> {escape_html(item.reason)}</div>
                            {pot_diff_html}
                            <details class="tech-details">
                                <summary>Technical match details</summary>
                                <div class="tech-details-body">
                                    Hybrid Score {item.hybrid_score:.3f} &middot; Cosine Similarity {item.semantic_score:.3f}
                                </div>
                            </details>
                        </div>
                        """
                    )

                    def _pot_row_status(row, _dec=pot_dec, _item=item):
                        d = _dec["decision"]
                        kept = _dec["kept_row_indices"]
                        if d == POTENTIAL_DECISION_REJECT:
                            return "Retained (Rejected)", "badge-high"
                        if d == POTENTIAL_DECISION_CONFIRM:
                            if not kept:
                                return "Choose to retain", "badge-review"
                            if row.row_index in kept:
                                return "Selected to retain", "badge-high"
                            return "Excluded", "badge-low"
                        return "Decision pending", "badge-review"

                    def _pot_is_retained(row, _dec=pot_dec):
                        d = _dec["decision"]
                        kept = _dec["kept_row_indices"]
                        if d == POTENTIAL_DECISION_REJECT:
                            return True
                        if d == POTENTIAL_DECISION_CONFIRM and kept:
                            return row.row_index in kept
                        return False

                    _render_csv_side_by_side_rows(
                        [item.row_a, item.row_b],
                        csv_dataset.headers,
                        row_status_fn=_pot_row_status,
                        differing_col_indices=pot_diff_cols,
                        is_retained_fn=_pot_is_retained,
                        original_column_count=csv_dataset.original_column_count,
                    )

                    st.radio(
                        f"Decision for Potential Match #{item.review_number}",
                        options=pot_options,
                        format_func=lambda opt, _pl=pot_labels: _pl[opt],
                        key=pot_key,
                        horizontal=True,
                        on_change=_on_csv_potential_change,
                        args=(item.row_index_a, item.row_index_b, pot_key, pot_keep_key),
                    )
                    selected_pot = st.session_state.get(pot_key, pot_dec["decision"])
                    render_html(
                        f'<div class="decision-help-text">{escape_html(pot_descriptions.get(selected_pot, ""))}</div>'
                    )

                    if selected_pot == POTENTIAL_DECISION_CONFIRM:
                        keep_labels = {
                            "undecided": "Not chosen yet (both remain retained)",
                            "keep_a": f"Confirm as duplicates and keep Record #{item.row_a.record_number}",
                            "keep_b": f"Confirm as duplicates and keep Record #{item.row_b.record_number}",
                            "keep_both": "Confirm match and keep both records",
                        }
                        st.radio(
                            f"Which record to keep for Potential Match #{item.review_number}",
                            options=list(keep_labels.keys()),
                            format_func=lambda opt, _kl=keep_labels: _kl[opt],
                            key=pot_keep_key,
                            horizontal=True,
                            on_change=_on_csv_potential_change,
                            args=(item.row_index_a, item.row_index_b, pot_key, pot_keep_key),
                        )

                    if pot_dec["decision"] == POTENTIAL_DECISION_REJECT:
                        _render_decision_feedback_box(
                            resolved=True,
                            action_label="Reject the match",
                            affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                            retained_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                            excluded_nums="",
                            outcome_text="These records stay ungrouped and both remain in your cleaned dataset.",
                        )
                    elif pot_dec["decision"] == POTENTIAL_DECISION_CONFIRM:
                        if kept_indices_p == (item.row_index_a,):
                            _render_decision_feedback_box(
                                resolved=True,
                                action_label=f"Confirm as duplicates — keep Record #{item.row_a.record_number}",
                                affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                                retained_nums=f"#{item.row_a.record_number}",
                                excluded_nums=f"#{item.row_b.record_number}",
                                outcome_text="Selected record stays in the cleaned dataset; the other record is listed in Excluded Records.",
                            )
                        elif kept_indices_p == (item.row_index_b,):
                            _render_decision_feedback_box(
                                resolved=True,
                                action_label=f"Confirm as duplicates — keep Record #{item.row_b.record_number}",
                                affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                                retained_nums=f"#{item.row_b.record_number}",
                                excluded_nums=f"#{item.row_a.record_number}",
                                outcome_text="Selected record stays in the cleaned dataset; the other record is listed in Excluded Records.",
                            )
                        elif kept_indices_p == (item.row_index_a, item.row_index_b):
                            _render_decision_feedback_box(
                                resolved=True,
                                action_label="Confirm match and keep both records",
                                affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                                retained_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                                excluded_nums="",
                                outcome_text="Both records remain in your cleaned dataset.",
                            )
                        else:
                            _render_decision_feedback_box(
                                resolved=False,
                                pending_message=(
                                    "Confirmed as duplicates, but no record selected to retain yet — "
                                    "choose which record to keep above. Both records remain safely retained meanwhile."
                                ),
                            )
                    else:
                        _render_decision_feedback_box(
                            resolved=False,
                            pending_message=(
                                "Left for later — no record has been grouped or excluded. "
                                "Both records remain retained unless you reject or confirm with an explicit retention choice."
                            ),
                        )

    with tab_critical:
        render_html(
            f"""
            <div class="section-status-row">
                <h3 class='section-heading' style='margin:0;'>Critical Differences</h3>
                <span class="section-status-chip">
                    <span class="match-badge {crit_status_cls}" style="margin-right:6px;">{escape_html(crit_status_lbl)}</span>
                    {escape_html(crit_status_det)}
                </span>
            </div>
            <p class='section-desc'>Similar records with important differences that need careful review. Both records are kept separately unless you explicitly choose one to retain.</p>
            """
        )
        if not review_plan.critical_differences:
            st.success("No critical factual conflicts were flagged across similar records.")
        else:
            first_pending_crit = next(
                (
                    item.alert_number
                    for item in review_plan.critical_differences
                    if not is_critical_difference_resolved(
                        get_critical_difference_decision(
                            decisions_state,
                            item.row_index_a,
                            item.row_index_b,
                        )
                    )
                ),
                review_plan.critical_differences[0].alert_number,
            )

            if len(review_plan.critical_differences) > 1:
                st.caption(
                    f"Showing {len(review_plan.critical_differences)} critical difference alerts. "
                    "Review one alert at a time to decide whether both records should stay separate."
                )

            for item in review_plan.critical_differences:
                crit_dec = get_critical_difference_decision(
                    decisions_state,
                    item.row_index_a,
                    item.row_index_b,
                )
                crit_resolved = is_critical_difference_resolved(crit_dec)
                crit_key = f"_rev_crit_{run_id}_{item.row_index_a}_{item.row_index_b}"
                if crit_key not in st.session_state:
                    st.session_state[crit_key] = crit_dec["decision"]

                crit_labels = {
                    CRITICAL_DECISION_PENDING: "Not decided yet (keep both for now)",
                    CRITICAL_DECISION_KEEP_BOTH: "Keep both records separately",
                    CRITICAL_DECISION_KEEP_A: f"Treat as duplicates — keep Record #{item.row_a.record_number}",
                    CRITICAL_DECISION_KEEP_B: f"Treat as duplicates — keep Record #{item.row_b.record_number}",
                }
                crit_descriptions = {
                    CRITICAL_DECISION_PENDING: "No decision saved yet. Both records stay retained separately.",
                    CRITICAL_DECISION_KEEP_BOTH: "Keep both records separately as distinct entries.",
                    CRITICAL_DECISION_KEEP_A: f"Retain Record #{item.row_a.record_number} and list Record #{item.row_b.record_number} as excluded.",
                    CRITICAL_DECISION_KEEP_B: f"Retain Record #{item.row_b.record_number} and list Record #{item.row_a.record_number} as excluded.",
                }
                crit_options = list(crit_labels.keys())

                conflict_bullets, signal_tech_lines = _describe_critical_signals(item)
                risk_summary = " | ".join(item.risk_flags) if item.risk_flags else "Protected from automatic merge"

                badge_cls = "badge-high" if crit_resolved else "badge-danger"
                badge_txt = (
                    crit_labels[crit_dec["decision"]]
                    if crit_resolved
                    else "Decision pending — Kept separate"
                )
                crit_sim_label = f"{item.hybrid_score:.0%} text similarity"
                expander_title = (
                    f"Critical Difference #{item.alert_number} · Records #{item.row_a.record_number} & #{item.row_b.record_number} "
                    f"· {badge_txt} · {crit_sim_label}"
                )

                with st.expander(
                    expander_title,
                    expanded=(item.alert_number == first_pending_crit),
                ):
                    render_html(
                        f"""
                        <div class="group-meta-bar">
                            <div>
                                <strong style="font-size:0.98rem; color:#0F172A;">Critical Difference #{item.alert_number}: Record #{item.row_a.record_number} &harr; Record #{item.row_b.record_number}</strong>
                                <div class="group-meta-sub">{escape_html(crit_sim_label)}</div>
                            </div>
                            <span class="match-badge {badge_cls}">{escape_html(badge_txt)}</span>
                        </div>
                        """
                    )

                    bullets_html = "".join(
                        (
                            f'<div style="margin-top:0.25rem;">'
                            f'<span class="conflict-item-title">{escape_html(lbl)}</span>'
                            f'{f" ({escape_html(vals)})" if vals else ""}: '
                            f'{escape_html(why)}'
                            f'</div>'
                        )
                        for lbl, vals, why in conflict_bullets
                    )
                    tech_conflict_html = "<br/>".join(escape_html(t) for t in signal_tech_lines)
                    render_html(
                        f"""
                        <div class="conflict-alert-box">
                            <div><strong>Important difference detected between similar records:</strong></div>
                            {bullets_html}
                            <details class="tech-details">
                                <summary>Technical conflict details</summary>
                                <div class="tech-details-body">
                                    <div>Hybrid Score {item.hybrid_score:.2f} &middot; Cosine Similarity {item.semantic_score:.2f}</div>
                                    <div>Signals: {tech_conflict_html}</div>
                                    <div>Risk flags: {escape_html(risk_summary)}</div>
                                </div>
                            </details>
                        </div>
                        """
                    )

                    crit_diff_cols = _compute_group_differing_columns(
                        [item.row_a, item.row_b],
                        csv_dataset.column_count,
                    )

                    def _crit_row_status(row, _dec=crit_dec):
                        d = _dec["decision"]
                        if d == CRITICAL_DECISION_KEEP_BOTH:
                            return "Kept separately", "badge-high"
                        if d in (CRITICAL_DECISION_KEEP_A, CRITICAL_DECISION_KEEP_B):
                            if row.row_index in _dec["kept_row_indices"]:
                                return "Selected to retain", "badge-high"
                            return "Excluded", "badge-low"
                        return "Decision pending", "badge-danger"

                    def _crit_is_retained(row, _dec=crit_dec):
                        d = _dec["decision"]
                        if d == CRITICAL_DECISION_KEEP_BOTH:
                            return True
                        if d in (CRITICAL_DECISION_KEEP_A, CRITICAL_DECISION_KEEP_B):
                            return row.row_index in _dec["kept_row_indices"]
                        return False

                    _render_csv_side_by_side_rows(
                        [item.row_a, item.row_b],
                        csv_dataset.headers,
                        row_status_fn=_crit_row_status,
                        differing_col_indices=crit_diff_cols,
                        is_retained_fn=_crit_is_retained,
                        original_column_count=csv_dataset.original_column_count,
                    )

                    st.radio(
                        f"Explicit decision for Critical Difference #{item.alert_number}",
                        options=crit_options,
                        format_func=lambda opt, _cl=crit_labels: _cl[opt],
                        key=crit_key,
                        horizontal=True,
                        on_change=_on_csv_critical_change,
                        args=(item.row_index_a, item.row_index_b, crit_key),
                    )
                    selected_crit = st.session_state.get(crit_key, crit_dec["decision"])
                    render_html(
                        f'<div class="decision-help-text">{escape_html(crit_descriptions.get(selected_crit, ""))}</div>'
                    )

                    d_crit = crit_dec["decision"]
                    if d_crit == CRITICAL_DECISION_KEEP_BOTH:
                        _render_decision_feedback_box(
                            resolved=True,
                            action_label="Keep both records separately",
                            affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                            retained_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                            excluded_nums="",
                            outcome_text="Both records remain kept separately in your cleaned dataset.",
                        )
                    elif d_crit == CRITICAL_DECISION_KEEP_A:
                        _render_decision_feedback_box(
                            resolved=True,
                            action_label=f"Treat as duplicates — keep Record #{item.row_a.record_number}",
                            affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                            retained_nums=f"#{item.row_a.record_number}",
                            excluded_nums=f"#{item.row_b.record_number}",
                            outcome_text="Selected record stays in the cleaned dataset; the other record is listed in Excluded Records.",
                        )
                    elif d_crit == CRITICAL_DECISION_KEEP_B:
                        _render_decision_feedback_box(
                            resolved=True,
                            action_label=f"Treat as duplicates — keep Record #{item.row_b.record_number}",
                            affected_nums=f"#{item.row_a.record_number}, #{item.row_b.record_number}",
                            retained_nums=f"#{item.row_b.record_number}",
                            excluded_nums=f"#{item.row_a.record_number}",
                            outcome_text="Selected record stays in the cleaned dataset; the other record is listed in Excluded Records.",
                        )
                    else:
                        _render_decision_feedback_box(
                            resolved=False,
                            pending_message=(
                                "No decision saved yet — both records remain safely retained separately "
                                "until you explicitly choose an action."
                            ),
                        )

    with tab_downloads:
        _render_csv_download_results_section(
            ctx=ctx,
            review_plan=review_plan,
            decisions_state=decisions_state,
            key_prefix="results_dl",
            precomputed_bundle=export_bundle,
            precomputed_error=export_error,
            progress=progress,
        )


def _render_csv_download_card(
    *,
    title,
    filename,
    desc,
    meta,
    csv_bytes,
    preview_df,
    btn_key,
    is_primary=False,
    horizontal_row=False,
):
    """Render one validated CSV export card, download button, and preview expander."""
    card_cls = "dl-primary-card" if is_primary else "dl-item-card"
    badge_html = '<span class="dl-primary-badge">Primary Output</span>' if is_primary else ""
    card_html = (
        f'<div class="{card_cls}">'
        f'  <div class="dl-card-header">'
        f'      <span class="dl-card-title">{escape_html(title)}</span>'
        f'      <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap;">'
        f'          {badge_html}'
        f'          <span class="dl-card-file">{escape_html(filename)}</span>'
        f'      </div>'
        f'  </div>'
        f'  <p class="dl-card-desc">{escape_html(desc)}</p>'
        f'  <p class="dl-card-meta">{escape_html(meta)}</p>'
        f'</div>'
    )
    btn_type = "primary" if is_primary else "secondary"
    btn_label = f"Download {title} (CSV)"

    if horizontal_row:
        col_info, col_btn = st.columns([2.15, 0.95], gap="medium", vertical_alignment="center")
        with col_info:
            render_html(card_html)
        with col_btn:
            st.download_button(
                label=btn_label,
                data=csv_bytes,
                file_name=filename,
                mime="text/csv",
                type=btn_type,
                key=btn_key,
                width="stretch",
            )
    else:
        render_html(card_html)
        st.download_button(
            label=btn_label,
            data=csv_bytes,
            file_name=filename,
            mime="text/csv",
            type=btn_type,
            key=btn_key,
            width="stretch",
        )

    with st.expander(f"Preview {title} ({len(preview_df)} row(s))", expanded=False):
        st.dataframe(
            preview_df,
            width="stretch",
            height=min(280, max(120, 42 + 35 * len(preview_df))),
        )


def _render_csv_download_results_section(
    ctx,
    review_plan,
    decisions_state,
    key_prefix="results_dl",
    precomputed_bundle=None,
    precomputed_error=None,
    progress=None,
):
    """Validate record-level reconciliation and render the 8 validated CSV downloads."""
    render_html("<h3 class='section-heading'>Download Results</h3>")
    render_html("<p class='section-desc'>Download your cleaned data and analysis reports.</p>")

    if progress is None:
        progress = compute_review_progress(review_plan, decisions_state)

    if precomputed_error is not None:
        st.error(
            f"Export blocked: Record-level reconciliation failed ({precomputed_error}). "
            "No CSV downloads are available until reconciliation succeeds."
        )
        return

    if precomputed_bundle is not None:
        bundle = precomputed_bundle
    else:
        try:
            bundle = generate_validated_csv_export_bundle(
                csv_dataset=ctx["csv_dataset"],
                review_plan=review_plan,
                decisions_state=decisions_state,
                total_matches=len(ctx["detailed_pairs"]),
                threshold=ctx["threshold"],
                source_name=ctx["source_name"],
                external_translation_enabled=bool(st.session_state.get("allow_external_translation", False)),
            )
        except (ReconciliationError, ValueError) as exc:
            st.error(
                f"Export blocked: Record-level reconciliation failed ({exc}). "
                "No CSV downloads are available until reconciliation succeeds."
            )
            return

    rec = bundle.reconciliation
    review_readiness_note = (
        "All review items have saved decisions."
        if progress.remaining_decisions == 0
        else f"{progress.remaining_decisions} review item(s) remain undecided and are retained safely in your cleaned CSV."
    )
    render_html(
        f"""
        <div class="summary-callout">
            <strong>Reconciliation Status:</strong> Verified &mdash; Original ({rec.original_count}) = Retained ({rec.retained_count}) + Excluded ({rec.excluded_count}). All 8 CSV exports are validated and ready to download.<br/>
            <span style="font-size:0.84rem;">{escape_html(review_readiness_note)} For spreadsheet safety, downloaded CSV cells starting with formula indicators (<code>=</code>, <code>+</code>, <code>-</code>, <code>@</code>, tab, or CR) are prefixed with a leading apostrophe (<code>&#x27;</code>); original in-memory records remain unchanged.</span>
        </div>
        """
    )

    # A. Final Dataset (Primary Download)
    render_html("<h4 class='dl-section-heading'>Final Dataset</h4>")
    _render_csv_download_card(
        title="Cleaned Dataset",
        filename="dupdetector_cleaned_dataset.csv",
        desc=(
            "This is your cleaned dataset. Records selected for retention are included. "
            "Unresolved records remain included by default."
        ),
        meta=(
            f"{rec.retained_count} of {rec.original_count} original row(s) included · "
            + (
                f"{ctx['csv_dataset'].original_column_count} original header(s) and "
                f"{ctx['csv_dataset'].extra_column_count} extra field col(s) preserved."
                if ctx["csv_dataset"].has_extra_columns
                else "All original columns and row order preserved."
            )
        ),
        csv_bytes=bundle.cleaned_csv_bytes,
        preview_df=bundle.cleaned_preview_df,
        btn_key=f"{key_prefix}_cleaned",
        is_primary=True,
        horizontal_row=True,
    )

    # B. Excluded Records
    render_html("<h4 class='dl-section-heading'>Excluded Records</h4>")
    _render_csv_download_card(
        title="Excluded Records",
        filename="dupdetector_excluded_records.csv",
        desc=(
            "Contains records excluded through explicit review decisions, with original record numbers, "
            "exclusion reasons, decision types, and retained record references. Excluded records are not permanently deleted."
        ),
        meta=f"{rec.excluded_count} excluded row(s) · All original columns preserved.",
        csv_bytes=bundle.excluded_csv_bytes,
        preview_df=bundle.excluded_preview_df,
        btn_key=f"{key_prefix}_excluded",
        is_primary=False,
        horizontal_row=True,
    )

    # C. Review Reports (Compact 2-column grid)
    render_html("<h4 class='dl-section-heading'>Review Reports</h4>")
    render_html(
        "<p class='dl-section-sub'>Detailed reports showing confirmed duplicate groups, unique records, potential matches, and critical differences.</p>"
    )
    review_reports = [
        {
            "title": "Confirmed Duplicate Groups Report",
            "filename": "dupdetector_confirmed_duplicate_groups.csv",
            "desc": "Lists each confirmed duplicate group with similarity scores, pairwise match explanations, review actions, and which records are retained or excluded.",
            "meta": f"{len(bundle.confirmed_groups_df)} confirmed duplicate group(s).",
            "csv_bytes": bundle.confirmed_groups_bytes,
            "preview_df": bundle.confirmed_groups_df,
            "btn_key": f"{key_prefix}_groups",
        },
        {
            "title": "Unique Records Report",
            "filename": "dupdetector_unique_records.csv",
            "desc": "Lists records with no confirmed duplicate match or review alert, retained by default with their original columns and retention reasons.",
            "meta": f"{len(bundle.unique_records_df)} unique/non-matched row(s).",
            "csv_bytes": bundle.unique_records_bytes,
            "preview_df": bundle.unique_records_df,
            "btn_key": f"{key_prefix}_unique",
        },
        {
            "title": "Potential Matches Report",
            "filename": "dupdetector_potential_matches.csv",
            "desc": "Lists borderline similar record pairs (never auto-grouped) along with similarity scores, review reasons, and your saved decisions.",
            "meta": f"{len(bundle.potential_matches_df)} candidate pair(s).",
            "csv_bytes": bundle.potential_matches_bytes,
            "preview_df": bundle.potential_matches_df,
            "btn_key": f"{key_prefix}_potential",
        },
        {
            "title": "Critical Differences Report",
            "filename": "dupdetector_critical_differences.csv",
            "desc": "Lists high-similarity pairs blocked from grouping due to conflicting details, showing detected conflicts and your explicit decisions.",
            "meta": f"{len(bundle.critical_differences_df)} conflict alert(s).",
            "csv_bytes": bundle.critical_differences_bytes,
            "preview_df": bundle.critical_differences_df,
            "btn_key": f"{key_prefix}_conflicts",
        },
    ]
    for row_start in range(0, len(review_reports), 2):
        cols = st.columns(2, gap="medium")
        for col, report_item in zip(cols, review_reports[row_start : row_start + 2]):
            with col:
                _render_csv_download_card(
                    title=report_item["title"],
                    filename=report_item["filename"],
                    desc=report_item["desc"],
                    meta=report_item["meta"],
                    csv_bytes=report_item["csv_bytes"],
                    preview_df=report_item["preview_df"],
                    btn_key=report_item["btn_key"],
                    is_primary=False,
                    horizontal_row=False,
                )

    # D. Audit & Summary
    render_html("<h4 class='dl-section-heading'>Audit &amp; Summary</h4>")
    render_html(
        "<p class='dl-section-sub'>Files that help you verify review decisions and understand the overall analysis outcome.</p>"
    )
    audit_reports = [
        {
            "title": "Review Decision Audit Report",
            "filename": "dupdetector_review_decision_audit.csv",
            "desc": "Shows the final disposition (RETAINED or EXCLUDED), review category, decision status, and reason for every original record.",
            "meta": f"{len(bundle.audit_df)} original row(s) accounted for.",
            "csv_bytes": bundle.audit_bytes,
            "preview_df": bundle.audit_df,
            "btn_key": f"{key_prefix}_audit",
        },
        {
            "title": "Analysis Summary Report",
            "filename": "dupdetector_analysis_summary.csv",
            "desc": "Summarizes analysis counts, review progress, reconciliation verification status, similarity threshold, and model settings.",
            "meta": f"{len(bundle.summary_df)} summary metric(s).",
            "csv_bytes": bundle.summary_bytes,
            "preview_df": bundle.summary_df,
            "btn_key": f"{key_prefix}_summary",
        },
    ]
    audit_cols = st.columns(2, gap="medium")
    for col, report_item in zip(audit_cols, audit_reports):
        with col:
            _render_csv_download_card(
                title=report_item["title"],
                filename=report_item["filename"],
                desc=report_item["desc"],
                meta=report_item["meta"],
                csv_bytes=report_item["csv_bytes"],
                preview_df=report_item["preview_df"],
                btn_key=report_item["btn_key"],
                is_primary=False,
                horizontal_row=False,
            )


def _set_page(page_name):
    """Switch active workspace page cleanly before script execution."""
    st.session_state["active_page"] = page_name
    st.session_state["_review_focus_notice"] = False


def _reset_results_cb():
    """Clear active results and return to Find Duplicates."""
    clear_analysis_state()
    st.session_state["active_page"] = "Find Duplicates"
    st.session_state["_review_focus_notice"] = False


def _focus_review_cb():
    """Highlight the inline review tabs on Analysis Results."""
    st.session_state["_review_focus_notice"] = True


def _sync_input_channel():
    st.session_state["input_channel"] = st.session_state.get("_w_input_channel", "CSV Spreadsheet")


def _sync_manual_text():
    st.session_state["manual_input_text"] = st.session_state.get("_w_manual_text", "")


def _sync_settings():
    if "_w_threshold" in st.session_state:
        st.session_state["threshold"] = float(st.session_state["_w_threshold"])
    if "_w_consent" in st.session_state:
        st.session_state["allow_external_translation"] = bool(st.session_state["_w_consent"])


def _sync_home_settings():
    if "_w_home_threshold" in st.session_state:
        st.session_state["threshold"] = float(st.session_state["_w_home_threshold"])
    if "_w_home_consent" in st.session_state:
        st.session_state["allow_external_translation"] = bool(st.session_state["_w_home_consent"])


def _queue_find_duplicates():
    """Snapshot current inputs before page transition and mark analysis pending."""
    if st.session_state.get("_analysis_in_progress", False):
        return
    channel = st.session_state.get("_w_input_channel", st.session_state["input_channel"])
    st.session_state["input_channel"] = channel
    if "_w_manual_text" in st.session_state:
        st.session_state["manual_input_text"] = st.session_state["_w_manual_text"]
    st.session_state["_analysis_in_progress"] = True
    st.session_state["_pending_run"] = True
    st.session_state["_pending_channel"] = channel
    st.session_state["_pending_manual_text"] = st.session_state["manual_input_text"]
    st.session_state["_pending_csv_file"] = st.session_state.get("_w_csv_file")
    st.session_state["_pending_pdf_file"] = st.session_state.get("_w_pdf_file")


def _render_no_results_empty_state(target_label):
    """Guide users back to Find Duplicates when visiting result pages before running analysis."""
    st.info(
        f"No analysis results are available yet to display {target_label}. "
        "Upload a file or enter text on the main workspace to begin."
    )
    st.button(
        "Back to Upload Workspace",
        type="primary",
        key=f"go_find_{target_label}",
        on_click=_set_page,
        args=("Find Duplicates",),
    )


def _render_back_to_home_button(key_suffix):
    st.button(
        "← Back to Upload Workspace",
        type="secondary",
        key=f"back_home_{key_suffix}",
        on_click=_set_page,
        args=("Find Duplicates",),
    )


def _render_top_navbar():
    """Render slim SaaS top navigation bar with logo left and compact utilities right."""
    active_page = st.session_state["active_page"]
    has_results = st.session_state.get("similarity_matrix") is not None

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        key="top_nav_bar",
    ):
        with st.container(horizontal=True, vertical_alignment="center", gap="small", width="content"):
            render_html(
                '<span class="brand-logo-wrap" aria-hidden="true">'
                '<svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
                '<rect width="28" height="28" rx="7" fill="#1D4ED8"/>'
                '<rect x="7" y="8" width="10" height="12" rx="2" fill="#93C5FD"/>'
                '<rect x="11" y="6" width="10" height="12" rx="2" fill="#FFFFFF"/>'
                '</svg></span>'
            )
            st.button(
                "DupDetector AI",
                key="nav_brand_home",
                type="secondary",
                on_click=_set_page,
                args=("Find Duplicates",),
            )

        with st.container(horizontal=True, vertical_alignment="center", gap="small", width="content"):
            st.button(
                "Help",
                key="nav_help",
                type="primary" if active_page == "Help" else "secondary",
                on_click=_set_page,
                args=("Help",),
            )
            with st.popover("Advanced Options"):
                if has_results:
                    st.button(
                        "Analysis Results",
                        key="menu_results",
                        width="stretch",
                        on_click=_set_page,
                        args=("Analysis Results",),
                    )
                    st.button(
                        "Downloads",
                        key="menu_downloads",
                        width="stretch",
                        on_click=_set_page,
                        args=("Downloads",),
                    )
                    st.divider()
                st.button(
                    "How It Works",
                    key="menu_how_it_works",
                    width="stretch",
                    on_click=_set_page,
                    args=("How It Works",),
                )
                st.button(
                    "Advanced Analysis",
                    key="menu_adv_analysis",
                    width="stretch",
                    on_click=_set_page,
                    args=("Advanced Analysis",),
                )
                st.button(
                    "Similarity Network Graph",
                    key="menu_graph",
                    width="stretch",
                    on_click=_set_page,
                    args=("Similarity Network Graph",),
                )
                st.button(
                    "Cosine Similarity Matrix",
                    key="menu_matrix",
                    width="stretch",
                    on_click=_set_page,
                    args=("Cosine Similarity Matrix",),
                )
                st.button(
                    "Advanced Settings",
                    key="menu_settings",
                    width="stretch",
                    on_click=_set_page,
                    args=("Advanced Settings",),
                )
                st.button(
                    "About DupDetector AI",
                    key="menu_about",
                    width="stretch",
                    on_click=_set_page,
                    args=("About DupDetector AI",),
                )
                if has_results:
                    st.divider()
                    st.button(
                        "Reset Current Results",
                        key="menu_reset_results",
                        width="stretch",
                        on_click=_reset_results_cb,
                    )


# Handle queued Find Duplicates execution before rendering navigation/workspace
_pending_feedback = None
if st.session_state.pop("_pending_run", False):
    try:
        _pend_channel = st.session_state.pop("_pending_channel", "CSV Spreadsheet")
        _pend_records = []
        _pend_csv_dataset = None
        _pend_source = "Manual Text Input"
        _pend_err = None

        if _pend_channel == "Manual Text":
            user_input = st.session_state.pop("_pending_manual_text", "")
            _pend_source = "Manual Text Input"
            if user_input:
                try:
                    _pend_records = parse_manual_records(user_input)
                except UploadValidationError as exc:
                    _pend_err = f"Validation error: {exc} Please adjust your text lines and try again."
        elif _pend_channel == "CSV Spreadsheet":
            _csv_file = st.session_state.pop("_pending_csv_file", None)
            if _csv_file is not None:
                _pend_source = getattr(_csv_file, "name", "Uploaded CSV")
                try:
                    raw_bytes = read_uploaded_file_bytes(_csv_file, "CSV")
                    _pend_csv_dataset = parse_csv_bytes_with_dataset(raw_bytes)
                    _pend_records = list(_pend_csv_dataset.records)
                except UploadValidationError as exc:
                    _pend_err = f"Unable to read CSV: {exc} Please upload a valid UTF-8 .csv file and try again."
        elif _pend_channel == "PDF Document":
            _pdf_file = st.session_state.pop("_pending_pdf_file", None)
            if _pdf_file is not None:
                _pend_source = getattr(_pdf_file, "name", "Uploaded PDF")
                try:
                    raw_bytes = read_uploaded_file_bytes(_pdf_file, "PDF")
                    _pend_records = parse_pdf_bytes(raw_bytes)
                except UploadValidationError as exc:
                    _pend_err = f"Unable to read PDF: {exc} Please upload a searchable text PDF and try again."

        if _pend_err:
            clear_analysis_state()
            _pending_feedback = ("error", _pend_err)
        elif not _pend_records:
            clear_analysis_state()
            _pending_feedback = (
                "warning",
                "No records to analyze yet. Upload a valid CSV or PDF file, or enter text lines in Manual Text.",
            )
        else:
            succeeded = _execute_pipeline_for_records(
                _pend_records,
                source_name=_pend_source,
                allow_external_translation=bool(st.session_state["allow_external_translation"]),
                csv_dataset=_pend_csv_dataset,
            )
            if succeeded:
                st.session_state["active_page"] = "Analysis Results"
                st.rerun()
    finally:
        st.session_state["_analysis_in_progress"] = False


# 6. SLIM TOP NAVIGATION BAR
_render_top_navbar()


# 7. MAIN WORKSPACE PAGE ROUTER
active_page = st.session_state["active_page"]

if active_page == "Find Duplicates":
  with st.container(key="page_find_duplicates"):
    render_html("""
    <div class="hero-centered">
        <h1>Find duplicates in your data</h1>
        <p>Upload. Compare. Review. Download.</p>
    </div>
    """)

    with st.container(border=True, key="central_upload_card"):
        current_channel = st.session_state.get("input_channel", "CSV Spreadsheet")
        if current_channel not in _INPUT_CHOICES:
            current_channel = "CSV Spreadsheet"

        option = st.radio(
            "Select Input Source",
            _INPUT_CHOICES,
            index=_INPUT_CHOICES.index(current_channel),
            format_func=lambda opt: _INPUT_DISPLAY_LABELS[opt],
            key="_w_input_channel",
            on_change=_sync_input_channel,
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state["input_channel"] = option

        data = []
        csv_dataset = None
        input_validation_error = False
        current_source_name = "Manual Text Input"
        max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)

        if option == "CSV Spreadsheet":
            render_html(
                f"""
                <div class="dropzone-intro">
                    <div class="dropzone-intro-title">Drop your CSV file here</div>
                    <div class="dropzone-intro-sub">or click to browse</div>
                    <div class="dropzone-intro-meta">CSV &middot; Maximum {max_mb} MB</div>
                </div>
                """
            )
            file = st.file_uploader(
                "Drop your CSV file here",
                type=["csv"],
                max_upload_size=max_mb,
                key="_w_csv_file",
                label_visibility="collapsed",
            )
            with st.popover("CSV matching info"):
                st.markdown(
                    "**First-column comparison:** DupDetector compares text in the first column to find duplicate and similar records. "
                    "All other columns, headers, and rows are preserved intact in your review workspace and downloaded files.\n\n"
                    f"Supports UTF-8 `.csv` files up to **{max_mb} MB** and **{MAX_RECORDS:,} matched records**."
                )
            if file:
                current_source_name = getattr(file, "name", "Uploaded CSV")
                try:
                    raw_bytes = read_uploaded_file_bytes(file, "CSV")
                    csv_dataset = parse_csv_bytes_with_dataset(raw_bytes)
                    data = list(csv_dataset.records)
                    size_label = _format_file_size(len(raw_bytes))
                    col_summary = (
                        f"{csv_dataset.original_column_count} header col(s) "
                        f"(+{csv_dataset.extra_column_count} extra field col(s))"
                        if csv_dataset.has_extra_columns
                        else f"{csv_dataset.column_count} col(s)"
                    )
                    render_html(
                        f"""
                        <div class="selected-file-row">
                            <div class="selected-file-main">
                                <span aria-hidden="true">&#128196;</span>
                                <strong>{html.escape(current_source_name)}</strong>
                                <span class="selected-file-meta">&middot; {html.escape(size_label)} &middot; {len(data)} record(s) ready &middot; {html.escape(col_summary)}</span>
                            </div>
                            <span class="status-badge-green">Valid UTF-8 CSV</span>
                        </div>
                        """
                    )
                    if csv_dataset.has_extra_columns:
                        st.info(
                            f"Some rows contain more fields than the header row "
                            f"({csv_dataset.original_column_count} original header column(s), up to {csv_dataset.column_count} fields). "
                            "Extra cells are preserved with synthetic display labels and remain intact in exports."
                        )
                except UploadValidationError as exc:
                    data = []
                    csv_dataset = None
                    input_validation_error = True
                    st.error(f"Unable to read CSV ({current_source_name}): {exc}")

        elif option == "PDF Document":
            render_html(
                f"""
                <div class="dropzone-intro">
                    <div class="dropzone-intro-title">Drop your PDF here</div>
                    <div class="dropzone-intro-sub">or click to browse</div>
                    <div class="dropzone-intro-meta">PDF &middot; Maximum {max_mb} MB &middot; {MAX_PDF_PAGES} pages &middot; {MAX_RECORDS:,} lines</div>
                </div>
                """
            )
            file = st.file_uploader(
                "Drop your PDF here",
                type=["pdf"],
                max_upload_size=max_mb,
                key="_w_pdf_file",
                label_visibility="collapsed",
            )
            render_html(
                '<div class="upload-hint-line">'
                '<span>Searchable text PDFs only (scanned/image-only PDFs are not supported &mdash; see Help).</span>'
                '</div>'
            )
            if file:
                current_source_name = getattr(file, "name", "Uploaded PDF")
                try:
                    raw_bytes = read_uploaded_file_bytes(file, "PDF")
                    data, pdf_pages = parse_pdf_bytes_with_metadata(raw_bytes)
                    size_label = _format_file_size(len(raw_bytes))
                    render_html(
                        f"""
                        <div class="selected-file-row">
                            <div class="selected-file-main">
                                <span aria-hidden="true">&#128196;</span>
                                <strong>{html.escape(current_source_name)}</strong>
                                <span class="selected-file-meta">&middot; {html.escape(size_label)} &middot; {pdf_pages} page(s) &middot; {len(data)} record(s)</span>
                            </div>
                            <span class="status-badge-green">Valid Searchable PDF</span>
                        </div>
                        """
                    )
                except UploadValidationError as exc:
                    data = []
                    input_validation_error = True
                    st.error(f"Unable to read PDF ({current_source_name}): {exc}")

        elif option == "Manual Text":
            user_input = st.text_area(
                "Records Input",
                value=st.session_state["manual_input_text"],
                key="_w_manual_text",
                on_change=_sync_manual_text,
                height=165,
                placeholder="Enter or paste one record per line...",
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
            render_html(
                f"""
                <div class="manual-count-row">
                    <span>One record per line (up to {MAX_RECORDS:,} records).</span>
                    <span class="status-badge-blue">{len(data)} record(s) ready</span>
                </div>
                """
            )

        if _pending_feedback is not None:
            level, msg = _pending_feedback
            if level == "warning":
                st.warning(msg)
            elif level == "error" and not input_validation_error:
                st.error(msg)

        if data and not input_validation_error and option in ("CSV Spreadsheet", "PDF Document"):
            with st.expander(f"Preview ({len(data)} record(s))", expanded=False):
                preview_rows = "".join(
                    f'<div class="preview-line"><strong>#{idx + 1}:</strong> {html.escape(item[:140])}</div>'
                    for idx, item in enumerate(data[:4])
                )
                more_note = (
                    f'<div style="font-size:0.75rem; color:#64748B; margin-top:4px;">Showing first 4 of {len(data)} records.</div>'
                    if len(data) > 4
                    else ""
                )
                render_html(f"{preview_rows}{more_note}")

        st.button(
            "Find Duplicates",
            type="primary",
            key="run_find_duplicates_btn",
            width="stretch",
            disabled=bool(st.session_state.get("_analysis_in_progress", False)),
            on_click=_queue_find_duplicates,
        )
        render_html(
            '<div class="minimal-trust-line">Your original data stays unchanged.</div>'
        )

        with st.expander("Advanced Settings", expanded=False):
            new_home_threshold = st.slider(
                "Similarity Cutoff Threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["threshold"]),
                step=0.05,
                key="_w_home_threshold",
                on_change=_sync_home_settings,
                help="Minimum hybrid score required for confirmed duplicate grouping (production default: 0.75).",
            )
            st.session_state["threshold"] = float(new_home_threshold)

            new_home_consent = st.checkbox(
                "Allow sending records that require translation to Google Translate",
                value=bool(st.session_state["allow_external_translation"]),
                key="_w_home_consent",
                on_change=_sync_home_settings,
            )
            st.session_state["allow_external_translation"] = bool(new_home_consent)
            st.caption(
                "Privacy notice: Analysis runs 100% locally by default so no text leaves this app. "
                "Google Translate is an external third-party service; when checked, only records requiring "
                "translation (non-English or ambiguous text) are sent externally. Do not submit confidential, "
                "personal, or sensitive information."
            )


elif active_page == "Analysis Results":
  with st.container(key="page_analysis_results"):
    if st.session_state["similarity_matrix"] is None:
        render_html(
            '<div class="page-hero"><h1>Analysis Results</h1>'
            '<p>Review confirmed duplicates, potential matches, and protected conflicts once your data is analyzed.</p></div>'
        )
        _render_no_results_empty_state("analysis results")
    else:
        ctx = _compute_current_results_context()
        total_records = len(ctx["original_data"])
        total_matches = len(ctx["detailed_pairs"])
        total_groups = len(ctx["groups"])
        potential_count = len(ctx["candidate_review_pairs"])
        critical_count = len(ctx["blocked_review_pairs"])
        threshold = ctx["threshold"]

        header_cols = st.columns([1.75, 1.55], gap="medium", vertical_alignment="center")
        with header_cols[0]:
            render_html(
                f"""
                <div class="page-hero" style="margin-bottom:0.4rem;">
                    <h1>Your analysis results</h1>
                    <p>Here's what we found in your data. &middot; Source: <strong>{escape_html(ctx['source_name'])}</strong></p>
                </div>
                """
            )
        with header_cols[1]:
            with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                if ctx["csv_dataset"] is None:
                    st.button(
                        "Review Results",
                        type="secondary",
                        key="results_review_focus",
                        on_click=_focus_review_cb,
                    )
                st.button(
                    "New Analysis",
                    type="secondary",
                    key="results_new_analysis",
                    on_click=_set_page,
                    args=("Find Duplicates",),
                )
                st.button(
                    "Download Reports",
                    type="primary",
                    key="results_open_downloads",
                    on_click=_set_page,
                    args=("Downloads",),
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

        if ctx["csv_dataset"] is not None:
            _render_csv_review_workflow(ctx)
        else:
            kpi_html = f"""
            <div class="kpi-container">
                <div class="kpi-card kpi-card-blue">
                    <div class="kpi-value">{total_records}</div>
                    <div class="kpi-label">Records Analyzed</div>
                    <div class="kpi-subtext">Original entries preserved</div>
                </div>
                <div class="kpi-card kpi-card-green">
                    <div class="kpi-value">{total_matches}</div>
                    <div class="kpi-label">Confirmed Duplicate Pairs</div>
                    <div class="kpi-subtext">In {total_groups} duplicate group(s) (&ge; {threshold:.2f})</div>
                </div>
                <div class="kpi-card kpi-card-review">
                    <div class="kpi-value">{potential_count}</div>
                    <div class="kpi-label">Potential Matches</div>
                    <div class="kpi-subtext">Needs human review</div>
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
                    <strong>Summary:</strong> Analyzed <strong>{total_records}</strong> records &mdash; found <strong>{total_matches}</strong> confirmed duplicate pair(s) across <strong>{total_groups}</strong> group(s), <strong>{potential_count}</strong> potential match(es) requiring review, and <strong>{critical_count}</strong> critical difference(s) automatically kept separate.
                </div>
                """
            )

            if st.session_state.get("_review_focus_notice"):
                st.info(
                    "Review each category below: Confirmed Duplicates (safe matches), Potential Matches (borderline candidates), "
                    "and Critical Differences (protected conflicts). When finished, click Download Reports."
                )

            tab1, tab2, tab3, tab4 = st.tabs([
                f"Confirmed Duplicates ({total_matches})",
                f"Potential Matches ({potential_count})",
                f"Critical Differences ({critical_count})",
                "Advanced Analysis",
            ])

            with tab1:
                _render_confirmed_duplicates_section(ctx)

            with tab2:
                _render_potential_matches_section(ctx)

            with tab3:
                _render_critical_differences_section(ctx)

            with tab4:
                render_html("<h3 class='section-heading'>Advanced Analysis</h3>")
                render_html(
                    "<p class='section-desc'>Inspect cluster relationships visually or review raw pairwise cosine similarity scores.</p>"
                )
                adv_btns = st.columns(3, gap="medium")
                with adv_btns[0]:
                    st.button(
                        "Open Full Similarity Graph",
                        key="tab4_open_graph",
                        width="stretch",
                        on_click=_set_page,
                        args=("Similarity Network Graph",),
                    )
                with adv_btns[1]:
                    st.button(
                        "Open Full Matrix View",
                        key="tab4_open_matrix",
                        width="stretch",
                        on_click=_set_page,
                        args=("Cosine Similarity Matrix",),
                    )
                with adv_btns[2]:
                    st.button(
                        "Open Advanced Settings",
                        key="tab4_open_settings",
                        width="stretch",
                        on_click=_set_page,
                        args=("Advanced Settings",),
                    )

                render_html("<h4 class='section-heading'>Similarity Network Graph</h4>")
                _render_graph_panel(ctx, checkbox_key="tab4_expand_graph")
                render_html("<h4 class='section-heading'>Cosine Similarity Matrix</h4>")
                _render_matrix_panel(ctx)


elif active_page == "Downloads":
  with st.container(key="page_downloads"):
    if st.session_state["similarity_matrix"] is None:
        render_html('<div class="page-hero"><h1>Download Reports</h1><p>Export structured CSV audit reports once analysis is complete.</p></div>')
        _render_no_results_empty_state("downloadable reports")
    else:
        ctx = _compute_current_results_context()

        top_cols = st.columns([2.1, 1.1], gap="medium", vertical_alignment="center")
        with top_cols[0]:
            render_html("""
            <div class="page-hero" style="margin-bottom:0.4rem;">
                <h1>Download Reports</h1>
                <p>Export verified CSV reports with original record numbers and full text preserved. No original data is modified or deleted.</p>
            </div>
            """)
        with top_cols[1]:
            with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                st.button(
                    "← Back to Results",
                    key="downloads_back_results",
                    type="secondary",
                    on_click=_set_page,
                    args=("Analysis Results",),
                )
                st.button(
                    "New Analysis",
                    key="downloads_new_analysis",
                    type="secondary",
                    on_click=_set_page,
                    args=("Find Duplicates",),
                )

        if ctx["csv_dataset"] is not None:
            decisions_state = _get_csv_review_decisions()
            review_plan = build_csv_review_plan(
                csv_dataset=ctx["csv_dataset"],
                record_indices=ctx["record_indices"],
                groups=ctx["groups"],
                raw_similarity_matrix=ctx["raw_similarity_matrix"],
                similarity_matrix=ctx["similarity_matrix"],
                pair_analyses=ctx["pair_analyses"],
                candidate_review_pairs=ctx["candidate_review_pairs"],
                blocked_review_pairs=ctx["blocked_review_pairs"],
                item_keywords=ctx["item_keywords"],
            )
            _render_csv_download_results_section(
                ctx=ctx,
                review_plan=review_plan,
                decisions_state=decisions_state,
                key_prefix="page_dl",
            )
        else:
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
                "merges clusters, or overwrites conflicting facts automatically. For spreadsheet safety, cells beginning "
                "with formula indicators (=, +, -, @, tab, or CR) are prefixed with a leading apostrophe (') in downloaded CSVs."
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
                col_info, col_btn = st.columns([2.2, 0.9], gap="medium", vertical_alignment="center")
                with col_info:
                    render_html(
                        f"""
                        <div class="export-card" style="margin-bottom:0.4rem;">
                            <strong style="font-size:0.98rem; color:#0F172A;">{title}</strong>
                            <p style="margin:3px 0 0 0; font-size:0.84rem; color:#475569;">{desc}</p>
                        </div>
                        """
                    )
                with col_btn:
                    st.download_button(
                        label=f"Download {title} (CSV)",
                        data=dataframe_to_csv_bytes(df_report),
                        file_name=filename,
                        mime="text/csv",
                        key=btn_key,
                        width="stretch",
                    )
                with st.expander(f"Preview {title} ({len(df_report)} row(s))", expanded=False):
                    st.dataframe(df_report, width="stretch", height=min(280, max(120, 42 + 35 * len(df_report))))


elif active_page == "Advanced Analysis":
    _render_back_to_home_button("adv_analysis")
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
    _render_back_to_home_button("graph")
    if st.session_state["similarity_matrix"] is None:
        render_html('<div class="page-hero"><h1>Similarity Network Graph</h1><p>Interactive topology showing how duplicate records cluster together.</p></div>')
        _render_no_results_empty_state("the similarity network graph")
    else:
        ctx = _compute_current_results_context()
        render_html('<div class="page-hero"><h1>Similarity Network Graph</h1><p>Click any node to highlight directly connected duplicates. Hover to read the full record text.</p></div>')
        _render_graph_panel(ctx, checkbox_key="dedicated_page_expand_graph")


elif active_page == "Cosine Similarity Matrix":
    _render_back_to_home_button("matrix")
    if st.session_state["similarity_matrix"] is None:
        render_html('<div class="page-hero"><h1>Cosine Similarity Matrix</h1><p>Pairwise semantic similarity matrix across all cleaned input records.</p></div>')
        _render_no_results_empty_state("the similarity matrix")
    else:
        ctx = _compute_current_results_context()
        render_html('<div class="page-hero"><h1>Cosine Similarity Matrix</h1><p>Raw pairwise semantic cosine similarity values calculated prior to hybrid conflict adjustments.</p></div>')
        _render_matrix_panel(ctx)


elif active_page == "Advanced Settings":
    _render_back_to_home_button("settings_top")
    render_html("""
    <div class="page-hero">
        <h1>Advanced Settings</h1>
        <p>Customize duplicate sensitivity and optional external translation preferences.</p>
    </div>
    """)

    render_html("""
    <div class="export-card">
        <strong style="color:#0F172A;">Matching Sensitivity</strong>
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
            width="stretch",
            on_click=_set_page,
            args=("Find Duplicates",),
        )
    with btn_cols[1]:
        if st.session_state["similarity_matrix"] is not None:
            st.button(
                "View Updated Results",
                type="secondary",
                key="settings_view_results",
                width="stretch",
                on_click=_set_page,
                args=("Analysis Results",),
            )


elif active_page == "How It Works":
  with st.container(key="page_how_it_works"):
    _render_back_to_home_button("how_it_works")
    render_html("""
    <div class="page-hero">
        <h1>How It Works</h1>
        <p>DupDetector AI cleans datasets and documents in four simple steps without losing important factual differences.</p>
    </div>
    """)
    render_html("""
    <div class="info-cards-grid">
        <div class="soft-info-card">
            <h4>1. Upload Data</h4>
            <p>Upload a UTF-8 CSV spreadsheet (first column), upload a searchable PDF document, or paste records line by line.</p>
        </div>
        <div class="soft-info-card">
            <h4>2. Find Duplicates</h4>
            <p>Local multilingual AI compares record meaning across languages while checking numbers, dates, IDs, entities, roles, and negations.</p>
        </div>
        <div class="soft-info-card">
            <h4>3. Review Results</h4>
            <p>Confirmed Duplicates are grouped clearly. Borderline pairs go to Potential Matches, and factual contradictions stay separated in Critical Differences.</p>
        </div>
        <div class="soft-info-card">
            <h4>4. Download Reports</h4>
            <p>Export clean CSV audit reports with original line numbers and text preserved. No records are ever removed automatically.</p>
        </div>
    </div>
    """)
    st.button(
        "Start Deduplicating",
        type="primary",
        key="how_start_btn",
        on_click=_set_page,
        args=("Find Duplicates",),
    )


elif active_page == "Help":
    _render_back_to_home_button("help")
    render_html("""
    <div class="page-hero">
        <h1>Help &amp; Quick Guide</h1>
        <p>Answers to common questions about supported files, scanned PDFs, matching sensitivity, and privacy.</p>
    </div>
    """)
    render_html(f"""
    <div class="info-cards-grid">
        <div class="soft-info-card">
            <h4>How Your CSV Is Analysed</h4>
            <p>DupDetector compares text in the <strong>first column</strong> to identify duplicate and similar records. Put comparable text (product descriptions, customer names, or transaction details) in column 1. All other columns, headers, and row order are preserved intact in your results and cleaned CSV downloads.</p>
        </div>
        <div class="soft-info-card">
            <h4>Supported Formats &amp; Limits</h4>
            <p>Upload a single UTF-8 <strong>.csv</strong> file, a single searchable <strong>.pdf</strong> file, or enter text lines directly. Maximum limits: <strong>{MAX_RECORDS:,} records</strong>, <strong>{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB</strong> file size, and <strong>{MAX_PDF_PAGES} PDF pages</strong>.</p>
        </div>
        <div class="soft-info-card">
            <h4>Why Scanned PDFs Are Not Supported</h4>
            <p>DupDetector AI reads selectable text layers directly from PDFs. Scanned or image-only PDFs are not supported because OCR is not implemented.</p>
        </div>
        <div class="soft-info-card">
            <h4>Safe Review &amp; Local-First Privacy</h4>
            <p>Confirmed Duplicates, Potential Matches, and Critical Differences are never merged or deleted automatically. Analysis runs locally by default; external Google Translate is strictly opt-in under Advanced Settings.</p>
        </div>
    </div>
    """)
    st.button(
        "Return to Upload Workspace",
        type="primary",
        key="help_return_home",
        on_click=_set_page,
        args=("Find Duplicates",),
    )


elif active_page == "About DupDetector AI":
    _render_back_to_home_button("about")
    render_html("""
    <div class="page-hero">
        <h1>About DupDetector AI</h1>
        <p>Multilingual deduplication built around accuracy, factual conflict protection, and local-first privacy.</p>
    </div>
    """)
    st.markdown(
        f"""
        - **Supported Input Types:** UTF-8 `.csv` spreadsheet (first column), searchable `.pdf` document, and line-by-line Manual Text.
        - **Processing Limits:** Up to **{MAX_RECORDS:,} records**, **{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB** per uploaded file, and **{MAX_PDF_PAGES} PDF pages**.
        - **Matching Engine:** `paraphrase-multilingual-MiniLM-L12-v2` combined with hybrid entity, numeric, date, identifier, negation, actor-role, and event-order checks (default cutoff `0.75`).
        - **Privacy Guarantee:** Analysis runs 100% locally by default. External Google Translate integration is strictly opt-in under **Advanced Settings**.
        - **Review & Safe Exports:** Interactive review across Confirmed Duplicates, Unique Records, Potential Matches, and Critical Differences with verified reconciliation (`Original = Retained + Excluded`), 8 spreadsheet-safe CSV exports in CSV mode, and 4 read-only reports in Manual/PDF mode. (OCR for scanned PDFs, multi-column weighted CSV matching, and `.xlsx` imports are not supported.)
        """
    )
