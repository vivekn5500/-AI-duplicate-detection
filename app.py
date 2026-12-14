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

# 4. PREMIUM DARK CSS INJECTION (Stripe, Notion, OpenAI Aesthetics)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* Global Typography & Scrollbars */
    html, body, [class*="css"], div[class*="st-"] {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Core Layout & Immersive Backgrounds */
    .stApp {
        background-color: #070A10 !important;
        color: #E2E8F0 !important;
    }
    
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1300px !important;
    }
    
    /* Hide Default Streamlit Header & Branding */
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
    
    /* Premium Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0D131F !important;
        border-right: 1px solid rgba(255, 255, 255, 0.04) !important;
    }
    
    section[data-testid="stSidebar"] .brand-sidebar {
        padding: 1.5rem 0 1rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 2rem;
    }
    
    /* Convert Sidebar Radio Option into Premium Custom Cards */
    div[data-testid="stRadio"] [role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 14px !important;
        padding: 5px 0 !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label {
        background: rgba(30, 41, 59, 0.3) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 14px !important;
        padding: 16px 20px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        width: 100% !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important;
        position: relative;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
        border-color: rgba(99, 102, 241, 0.4) !important;
        background: rgba(30, 41, 59, 0.5) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.1) !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input[type="radio"]:checked) {
        border-color: #6366F1 !important;
        background: rgba(99, 102, 241, 0.12) !important;
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.25), inset 0 0 0 1px rgba(99, 102, 241, 0.3) !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input[type="radio"]:checked)::before {
        content: "";
        position: absolute;
        top: 18px;
        right: 20px;
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 10px #10B981, 0 0 20px #10B981;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(1)::after {
        content: "Analyze raw text inputs directly inside a modern editor canvas.";
        font-size: 0.8rem !important;
        color: #64748B !important;
        margin-top: 6px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(2)::after {
        content: "Upload CSV tables to batch process row entries for cluster mapping.";
        font-size: 0.8rem !important;
        color: #64748B !important;
        margin-top: 6px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(3)::after {
        content: "Upload multi-page PDF documents to extract and clean textual elements.";
        font-size: 0.8rem !important;
        color: #64748B !important;
        margin-top: 6px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label [data-testid="stMarkdownContainer"] p {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #F8FAFC !important;
        margin: 0 !important;
        letter-spacing: -0.01em !important;
    }
    
    /* Sidebar Input Canvas styling */
    .input-card-header {
        margin: 1.5rem 0 0.8rem 0;
    }
    .input-card-header h4 {
        margin: 0 0 4px 0 !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: #E2E8F0 !important;
    }
    .input-card-header p {
        margin: 0 !important;
        font-size: 0.8rem !important;
        color: #64748B !important;
    }
    
    /* Code Canvas Textarea */
    div[data-testid="stTextArea"] textarea {
        background-color: #090D16 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
        color: #E2E8F0 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.85rem !important;
        padding: 16px !important;
        line-height: 1.6 !important;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.2) !important;
        transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
    }
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2), inset 0 2px 4px rgba(0, 0, 0, 0.2) !important;
    }
    
    /* Drag & Drop File Upload Canvas */
    div[data-testid="stFileUploader"] {
        background-color: #090D16 !important;
        border: 1px dashed rgba(99, 102, 241, 0.3) !important;
        border-radius: 12px !important;
        padding: 24px !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #6366F1 !important;
        background-color: rgba(99, 102, 241, 0.03) !important;
    }
    
    /* Primary Sidebar Execution Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
        border: none !important;
        border-radius: 12px !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        padding: 14px 24px !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100% !important;
        letter-spacing: 0.02em !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
        background: linear-gradient(135deg, #818CF8 0%, #6366F1 100%) !important;
    }
    div.stButton > button[kind="primary"]:active {
        transform: translateY(0) !important;
    }
    
    /* Logo pulses */
    .sidebar-logo-pulse {
        width: 8px;
        height: 8px;
        background-color: #6366F1;
        border-radius: 50%;
        box-shadow: 0 0 8px #6366F1;
        display: inline-block;
        animation: pulse-blue 2s infinite;
    }
    @keyframes pulse-blue {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(99, 102, 241, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(99, 102, 241, 0); }
    }
    
    /* Premium Title Header Banner */
    .hero-container {
        background: radial-gradient(120% 120% at 50% 0%, rgba(99, 102, 241, 0.12) 0%, rgba(7, 10, 16, 0) 60%), 
                    rgba(13, 19, 31, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        padding: 2.2rem;
        margin-bottom: 2.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 2rem;
        backdrop-filter: blur(16px);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
    }
    
    .hero-content {
        flex: 2;
        min-width: 320px;
    }
    
    .hero-logo-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 12px;
    }
    
    .hero-badge {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(139, 92, 246, 0.2) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        color: #818CF8;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 20px;
        letter-spacing: 0.05em;
    }
    
    .hero-status {
        color: #10B981;
        font-size: 0.75rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    
    .status-pulse {
        width: 6px;
        height: 6px;
        background-color: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10B981;
        display: inline-block;
        animation: pulse-green 1.8s infinite;
    }
    @keyframes pulse-green {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    
    .hero-title {
        font-size: 2.4rem !important;
        font-weight: 800 !important;
        margin: 0 0 8px 0 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.1 !important;
        background: linear-gradient(to right, #F8FAFC 30%, #CBD5E1 70%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }
    
    .hero-title .highlight {
        background: linear-gradient(135deg, #818CF8 0%, #34D399 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }
    
    .hero-subtitle {
        font-size: 1.05rem !important;
        color: #94A3B8 !important;
        margin: 0 !important;
        font-weight: 300 !important;
        line-height: 1.5 !important;
    }
    
    .hero-stats {
        flex: 1.5;
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        justify-content: flex-end;
        min-width: 280px;
    }
    
    /* Stats Specification Cards */
    .spec-card {
        background: rgba(9, 13, 22, 0.5) !important;
        border: 1px solid rgba(255, 255, 255, 0.03) !important;
        padding: 14px 18px !important;
        border-radius: 12px !important;
        text-align: left !important;
        min-width: 140px !important;
        flex: 1 !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15) !important;
    }
    
    .spec-value {
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        color: #F1F5F9 !important;
        margin-bottom: 2px !important;
        background: none !important;
        -webkit-text-fill-color: initial !important;
    }
    
    .spec-label {
        font-size: 0.72rem !important;
        color: #64748B !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }
    
    /* Welcome landing layout styling */
    .welcome-section {
        background: rgba(13, 19, 31, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 20px;
        padding: 2.2rem;
        height: 100%;
        backdrop-filter: blur(10px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    .welcome-heading {
        color: #F8FAFC !important;
        font-size: 1.35rem !important;
        font-weight: 700 !important;
        margin-top: 0 !important;
        margin-bottom: 0.8rem !important;
        letter-spacing: -0.02em !important;
    }
    .welcome-desc {
        color: #94A3B8;
        font-size: 0.95rem;
        line-height: 1.6;
        margin-bottom: 1.5rem;
    }
    .architecture-diagram-container {
        background: #05070B;
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 14px;
        padding: 1.5rem;
        display: flex;
        justify-content: center;
        align-items: center;
    }
    .welcome-feature-card {
        display: flex;
        gap: 1.2rem;
        background: rgba(30, 41, 59, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.03);
        border-radius: 14px;
        padding: 1.1rem;
        margin-bottom: 1.1rem;
        transition: all 0.3s ease;
    }
    .welcome-feature-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.25);
        background: rgba(30, 41, 59, 0.35);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
    }
    .feature-icon {
        font-size: 1.4rem;
        background: rgba(99, 102, 241, 0.1);
        border-radius: 10px;
        width: 44px;
        height: 44px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid rgba(99, 102, 241, 0.25);
    }
    .feature-text {
        flex: 1;
    }
    .feature-text h4 {
        color: #F1F5F9 !important;
        margin: 0 0 4px 0 !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
    }
    .feature-text p {
        color: #94A3B8;
        margin: 0 !important;
        font-size: 0.8rem !important;
        line-height: 1.45 !important;
    }
    
    /* Modern KPI Cards Grid */
    .kpi-container {
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        margin-bottom: 2.2rem;
    }
    .kpi-card {
        flex: 1;
        min-width: 220px;
        background: linear-gradient(135deg, rgba(13, 19, 31, 0.4) 0%, rgba(9, 13, 22, 0.6) 100%);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(10px);
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        animation: fadeInUp 0.5s ease-out forwards;
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 3px;
        opacity: 0.8;
    }
    .kpi-card-blue::before {
        background: linear-gradient(90deg, #60A5FA, #3B82F6);
    }
    .kpi-card-amber::before {
        background: linear-gradient(90deg, #FBBF24, #D97706);
    }
    .kpi-card-emerald::before {
        background: linear-gradient(90deg, #34D399, #059669);
    }
    .kpi-card:hover {
        transform: translateY(-5px);
        border-color: rgba(99, 102, 241, 0.35);
        box-shadow: 0 15px 35px rgba(99, 102, 241, 0.18);
    }
    .kpi-value {
        font-size: 2.85rem;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 0.4rem;
        color: #F8FAFC;
        letter-spacing: -0.03em;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #64748B;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    
    /* Stripe/Notion Sub-navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
        padding-bottom: 6px !important;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 18px !important;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        color: #64748B !important;
        transition: all 0.3s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #E2E8F0 !important;
        background-color: rgba(255, 255, 255, 0.03) !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(99, 102, 241, 0.1) !important;
        color: #818CF8 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #6366F1 !important;
    }
    
    /* Cluster Group Cards */
    .group-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.15) 0%, rgba(13, 19, 31, 0.3) 100%);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-left: 4px solid #6366F1;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        transition: all 0.3s ease;
    }
    .group-card:hover {
        transform: translateX(4px);
        border-color: rgba(99, 102, 241, 0.3);
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.25) 0%, rgba(13, 19, 31, 0.4) 100%);
    }
    .group-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        letter-spacing: -0.01em;
    }
    .group-item {
        font-size: 0.95rem;
        color: #CBD5E1;
        padding: 0.6rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.03);
        line-height: 1.5;
    }
    .group-item:last-of-type {
        border-bottom: none;
    }
    
    /* YAKE Keyword Badges */
    .badge-container {
        margin-top: 1rem;
    }
    .keyword-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.08);
        color: #818CF8;
        border: 1px solid rgba(99, 102, 241, 0.2);
        padding: 0.3rem 0.7rem;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
        transition: all 0.2s ease;
    }
    .keyword-badge:hover {
        background: rgba(99, 102, 241, 0.18);
        color: #F8FAFC;
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Diagnostic Overlapping Match Cards */
    .match-card {
        background: rgba(13, 19, 31, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.1rem;
        transition: all 0.3s ease;
    }
    .match-card:hover {
        border-color: rgba(99, 102, 241, 0.25);
        background: rgba(13, 19, 31, 0.4);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .match-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    .match-text-container {
        font-size: 0.95rem;
        color: #E2E8F0;
        line-height: 1.6;
    }
    .match-badge {
        font-size: 0.75rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 8px;
        letter-spacing: 0.03em;
    }
    .badge-high {
        background-color: rgba(16, 185, 129, 0.08) !important;
        color: #34D399 !important;
        border: 1px solid rgba(16, 185, 129, 0.2) !important;
    }
    .badge-medium {
        background-color: rgba(245, 158, 11, 0.08) !important;
        color: #FBBF24 !important;
        border: 1px solid rgba(245, 158, 11, 0.2) !important;
    }
    .badge-low {
        background-color: rgba(239, 68, 68, 0.08) !important;
        color: #F87171 !important;
        border: 1px solid rgba(239, 68, 68, 0.2) !important;
    }
    
    /* Control Bar Legend & Size Selectors */
    .graph-legend-container {
        display: flex;
        align-items: center;
        gap: 16px;
        background: rgba(13, 19, 31, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.04);
        padding: 8px 16px;
        border-radius: 10px;
        width: fit-content;
        margin-bottom: 1rem;
    }
    .legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.8rem;
        color: #94A3B8;
    }
    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #090D16;
        border: 2px solid #6366F1;
        display: inline-block;
    }
    .legend-line {
        width: 24px;
        height: 2px;
        background: rgba(99, 102, 241, 0.35);
        display: inline-block;
    }
    
    /* Glassmorphic Alert Banners */
    div[data-testid="stNotification"] {
        background: rgba(13, 19, 31, 0.4) !important;
        border: 1px solid rgba(255, 255, 255, 0.04) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(10px) !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1) !important;
    }
    div[data-testid="stNotification"] [data-testid="stNotificationContent"] {
        color: #CBD5E1 !important;
    }
    
    /* Style Slider Component */
    div[data-testid="stSlider"] div[data-testid="stWidgetLabel"] p {
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: #CBD5E1 !important;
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

    # Set PyVis configurations aligning to modern dark layout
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
                "face": "Outfit"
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
        <div style="display:flex; align-items:center; gap:10px;">
            <span class="sidebar-logo-pulse"></span>
            <h2 style='margin:0; font-weight:800; color:#F8FAFC; font-size:1.45rem; letter-spacing:-0.02em;'>DUPDETECTOR <span style="color:#6366F1;">AI</span></h2>
        </div>
        <p style='margin:4px 0 0 0; color:#64748B; font-size:0.72rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em;'>AI Pipeline Channel</p>
    </div>
    """)
    
    st.subheader("📂 Ingestion Channel")
    option = st.radio(
        "Select Input Source", 
        ["Manual Feed", "CSV Spreadsheet", "PDF Document"],
        label_visibility="collapsed"
    )
    
    data = []
    input_validation_error = False
    
    # Render input configurations matching the redesigned canvas card system
    if option == "Manual Feed":
        render_html("""
        <div class="input-card-header">
            <h4>Manual Text Canvas</h4>
            <p>Input raw text lines manually (one record per line):</p>
        </div>
        """)
        user_input = st.text_area(
            "Records Input", 
            value="The weather is very sunny and warm today.\nIt is extremely bright, sunny, and warm outside.\nMachine learning models require a lot of computational power.\nTraining neural networks is computationally expensive.\nEl clima está muy soleado hoy.\nDesigning databases requires normal form scaling.",
            height=180,
            label_visibility="collapsed"
        )
        if user_input:
            try:
                data = parse_manual_records(user_input)
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"⚠️ {exc}")
            
    elif option == "CSV Spreadsheet":
        render_html("""
        <div class="input-card-header">
            <h4>Structured Spreadsheet Channel</h4>
            <p>Upload CSV table (first column parsed):</p>
        </div>
        """)
        file = st.file_uploader("Upload CSV File", type=["csv"], label_visibility="collapsed")
        if file:
            try:
                raw_bytes = read_uploaded_file_bytes(file, "CSV")
                data = parse_csv_bytes(raw_bytes)
                st.success(f"✓ Loaded {len(data)} rows successfully")
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"⚠️ {exc}")
            
    elif option == "PDF Document":
        render_html("""
        <div class="input-card-header">
            <h4>PDF Document Reader</h4>
            <p>Upload PDF file to extract line records:</p>
        </div>
        """)
        file = st.file_uploader("Upload PDF File", type=["pdf"], label_visibility="collapsed")
        if file:
            try:
                raw_bytes = read_uploaded_file_bytes(file, "PDF")
                data = parse_pdf_bytes(raw_bytes)
                st.success(f"✓ Extracted {len(data)} document elements")
            except UploadValidationError as exc:
                data = []
                input_validation_error = True
                st.error(f"⚠️ {exc}")

    st.markdown("<hr style='border-color: rgba(255,255,255,0.05); margin: 1.8rem 0 1.2rem 0;'>", unsafe_allow_html=True)
    st.subheader("🎚️ Model Parameters")
    threshold = st.slider("Similarity Cutoff Threshold", min_value=0.0, max_value=1.0, value=0.75, step=0.05)

    allow_external_translation = st.checkbox(
        "Allow sending records that require translation to Google Translate",
        value=False,
    )
    st.caption(
        "External provider notice: Google Translate is an external third-party service. "
        "When checked, only records requiring translation (non-English or ambiguous text) "
        "are sent externally; when unchecked, no text leaves this application. Do not "
        "submit confidential, personal, or sensitive information."
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    run_pipeline = st.button("⚡ Execute AI Analysis", type="primary", use_container_width=True)

# 7. HEADER RENDER ENGINE
def render_hero_header(stats_html=None):
    if stats_html is None:
        stats_html = """
        <div class="spec-card">
            <div class="spec-value">Sentence-BERT</div>
            <div class="spec-label">Neural Engine</div>
        </div>
        <div class="spec-card">
            <div class="spec-value">384 Dimensions</div>
            <div class="spec-label">Vector Space</div>
        </div>
        <div class="spec-card">
            <div class="spec-value">Multilingual</div>
            <div class="spec-label">Language Parser</div>
        </div>
        """
    hero_html = f"""
    <div class="hero-container">
        <div class="hero-content">
            <div class="hero-logo-row">
                <span class="hero-badge">ENTERPRISE CORE</span>
                <span class="hero-status"><span class="status-pulse"></span> PIPELINE ACTIVE</span>
            </div>
            <h1 class="hero-title">⚡ DUPDETECTOR <span class="highlight">AI</span></h1>
            <p class="hero-subtitle">High-Performance Neural Text De-duplication & Cluster Analytics Dashboard</p>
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

    # Compile dynamic metrics cards for the header stats block
    stats_html = f"""
    <div class="spec-card" style="border-top:3px solid #3B82F6 !important;">
        <div class="spec-value">{total_records}</div>
        <div class="spec-label">Records Analyzed</div>
    </div>
    <div class="spec-card" style="border-top:3px solid #F59E0B !important;">
        <div class="spec-value">{total_matches}</div>
        <div class="spec-label">Connections</div>
    </div>
    <div class="spec-card" style="border-top:3px solid #10B981 !important;">
        <div class="spec-value">{total_groups}</div>
        <div class="spec-label">Duplicate Groups</div>
    </div>
    """
    
    # Render premium header
    render_hero_header(stats_html)
    
    # 10. KPI METRIC CARDS
    kpi_html = f"""
    <div class="kpi-container">
        <div class="kpi-card kpi-card-blue">
            <div class="kpi-value">{total_records}</div>
            <div class="kpi-label">Total Input Nodes</div>
        </div>
        <div class="kpi-card kpi-card-amber">
            <div class="kpi-value">{total_matches}</div>
            <div class="kpi-label">Similar Matches (&ge; {threshold:.2f})</div>
        </div>
        <div class="kpi-card kpi-card-emerald">
            <div class="kpi-value">{total_groups}</div>
            <div class="kpi-label">Aggregated Clusters</div>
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
        "📊 Duplicate Clusters", 
        "🌐 Similarity Network Graph", 
        "🔍 Detailed Matched Pairs", 
        "📑 Cosine Matrix Heatmap"
    ])
    
    # TAB 1: DUPLICATE CLUSTERS
    with tab1:
        render_html("<h3 style='color:#F8FAFC; margin-top:1.5rem; font-weight:700;'>Cluster Analysis Groups</h3>")
        render_html(
            f"<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>Below are clusters of records sharing semantic similarity at or above the set cutoff parameter (Score &ge; {threshold:.2f}). Hybrid checks filter critical-difference conflicts.</p>"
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
        render_html("<h3 style='color:#F8FAFC; margin-top:1.5rem; font-weight:700;'>Network Topology Space</h3>")
        render_html("<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>Nodes represent input items. Edges indicate semantic connections. Click on a node to isolate its connected duplicates.</p>")
        
        # Legend and Maximize Control bar for graph
        graph_ctrl_cols = st.columns([1, 1], gap="medium")
        with graph_ctrl_cols[0]:
            render_html("""
            <div class="graph-legend-container">
                <div class="legend-item"><span class="legend-dot"></span> Node</div>
                <div class="legend-item"><span class="legend-line"></span> Semantic Link (Score &ge; Threshold)</div>
            </div>
            """)
            
        with graph_ctrl_cols[1]:
            st.markdown('<div style="text-align: right; margin-top:4px;">', unsafe_allow_html=True)
            expand_graph = st.checkbox("🖥️ Maximize Visualization Space", value=False)
            st.markdown('</div>', unsafe_allow_html=True)
            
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

        # Re-generate Graph HTML in memory using dynamic settings
        graph_html = create_graph(original_data, similarity_matrix, threshold, height=graph_height)
        
        # Inject custom styles/fonts inside the iframe for cohesive design
        font_link = '<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">'
        graph_html = graph_html.replace("</head>", f"{font_link}</head>")
        
        components.html(graph_html, height=graph_height + 10)
        
    # TAB 3: DETAILED MATCHED PAIRS
    with tab3:
        render_html("<h3 style='color:#F8FAFC; margin-top:1.5rem; font-weight:700;'>Diagnostic Match Logs</h3>")
        render_html(
            f"<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>Candidate pairs meeting the selected cutoff (Hybrid Score &ge; {threshold:.2f}). Severity badges reflect fixed similarity-strength bands (EXACT DUPLICATE: identical original text; CRITICAL: &ge; 0.90; MODERATE: 0.80&ndash;0.89; LOW: &lt; 0.80) independent of the cutoff slider.</p>"
        )
        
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
                    "<h4 style='color:#FBBF24; margin-top:1.75rem; font-weight:700;'>"
                    "Critical Difference &amp; Human-Review Alerts</h4>"
                )
                render_html(
                    f"<p style='color:#94A3B8; font-size:0.9rem; margin-bottom:1.0rem;'>"
                    f"Pairs with Semantic Similarity &ge; {threshold:.2f} that were prevented from automatic duplicate grouping because critical differences were detected.</p>"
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
                            badge_style="badge-high",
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
                    "<h4 style='color:#38BDF8; margin-top:1.75rem; font-weight:700;'>"
                    "Potential Semantic Matches (Candidate Review &mdash; Not Auto-Grouped)</h4>"
                )
                render_html(
                    f"<p style='color:#94A3B8; font-size:0.9rem; margin-bottom:1.0rem;'>"
                    f"Pairs below the confirmed match cutoff ({threshold:.2f}) with zero critical differences detected, surfaced for human review based on borderline semantic or cross-lingual corroboration. Excluded from duplicate clusters and KPI counts.</p>"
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
                            badge_style="badge-medium",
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
                        )
                    )
                if len(candidate_review_pairs) > max_displayed_alerts:
                    st.info(
                        f"Showing top {max_displayed_alerts} of {len(candidate_review_pairs)} candidate-review pairs sorted by hybrid score."
                    )
                
    # TAB 4: COSINE MATRIX HEATMAP
    with tab4:
        render_html("<h3 style='color:#F8FAFC; margin-top:1.5rem; font-weight:700;'>Raw Cosine Similarity Matrix</h3>")
        render_html("<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>Raw vectors representing exact cosine scores calculated between all parsed records.</p>")
        
        matrix_labels = [
            f"Item {record_indices[idx] + 1} ({text[:25]}...)"
            if len(text) > 25
            else f"Item {record_indices[idx] + 1} ({text})"
            for idx, text in enumerate(original_data)
        ]
        df_matrix = pd.DataFrame(raw_similarity_matrix, columns=matrix_labels, index=matrix_labels)
        
        # Display the formatted dataframe
        st.dataframe(df_matrix, use_container_width=True)
        st.success("✓ Matrix computations successfully mapped.")

else:
    # Render premium header
    render_hero_header()
    
    # 12. INITIAL WELCOME CANVAS (Empty State Redesign)
    welcome_cols = st.columns([1.1, 0.9], gap="large")
    
    with welcome_cols[0]:
        render_html("""
        <div class="welcome-section">
            <h3 class="welcome-heading">⚡ Pipeline System Architecture</h3>
            <p class="welcome-desc">
                DupDetector AI translates, tokenizes, and maps your input records onto a high-dimensional vector space. Nodes and linkages represent deep semantic correlation computed using SOTA deep learning.
            </p>
            <div class="architecture-diagram-container">
                <svg viewBox="0 0 580 220" width="100%" height="auto" style="display: block;">
                    <defs>
                        <linearGradient id="grad-blue" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stop-color="#818cf8"/>
                            <stop offset="100%" stop-color="#6366f1"/>
                        </linearGradient>
                        <linearGradient id="grad-green" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stop-color="#34d399"/>
                            <stop offset="100%" stop-color="#059669"/>
                        </linearGradient>
                        <linearGradient id="grad-purple" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stop-color="#a78bfa"/>
                            <stop offset="100%" stop-color="#8b5cf6"/>
                        </linearGradient>
                        <linearGradient id="line-glow" x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stop-color="#6366f1" stop-opacity="0.3"/>
                            <stop offset="50%" stop-color="#818cf8" stop-opacity="0.8"/>
                            <stop offset="100%" stop-color="#34d399" stop-opacity="0.3"/>
                        </linearGradient>
                    </defs>
                    <!-- Flow Lines -->
                    <path d="M 90 110 L 150 110" stroke="url(#line-glow)" stroke-width="3" fill="none"/>
                    <path d="M 230 110 L 290 110" stroke="url(#line-glow)" stroke-width="3" fill="none"/>
                    <path d="M 370 110 L 430 110" stroke="url(#line-glow)" stroke-width="3" fill="none"/>
                    
                    <!-- Step 1 Node -->
                    <rect x="10" y="70" width="80" height="80" rx="14" fill="#090D16" stroke="rgba(255,255,255,0.06)" stroke-width="1.5"/>
                    <text x="50" y="105" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700" font-family="'Outfit', sans-serif">1. INPUT</text>
                    <text x="50" y="125" text-anchor="middle" fill="#64748b" font-size="9" font-family="'Outfit', sans-serif">Manual/CSV/PDF</text>
                    
                    <!-- Step 2 Node -->
                    <rect x="150" y="70" width="80" height="80" rx="14" fill="#090D16" stroke="rgba(255,255,255,0.06)" stroke-width="1.5"/>
                    <text x="190" y="100" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700" font-family="'Outfit', sans-serif">2. TRANSLATE</text>
                    <text x="190" y="118" text-anchor="middle" fill="#64748b" font-size="9" font-family="'Outfit', sans-serif">Auto Translation</text>
                    <text x="190" y="132" text-anchor="middle" fill="#64748b" font-size="9" font-family="'Outfit', sans-serif">& Cleaning</text>
                    
                    <!-- Step 3 Node -->
                    <rect x="290" y="70" width="80" height="80" rx="14" fill="#090D16" stroke="rgba(255,255,255,0.06)" stroke-width="1.5"/>
                    <text x="330" y="98" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700" font-family="'Outfit', sans-serif">3. VECTORIZE</text>
                    <text x="330" y="116" text-anchor="middle" fill="#818cf8" font-size="9" font-weight="600" font-family="'Outfit', sans-serif">S-BERT Model</text>
                    <text x="330" y="130" text-anchor="middle" fill="#64748b" font-size="9" font-family="'Outfit', sans-serif">384d Space</text>
                    
                    <!-- Step 4 Node -->
                    <rect x="430" y="70" width="140" height="80" rx="14" fill="rgba(99, 102, 241, 0.08)" stroke="#6366f1" stroke-width="1.5"/>
                    <text x="500" y="100" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700" font-family="'Outfit', sans-serif">4. ANALYTICS</text>
                    <text x="500" y="118" text-anchor="middle" fill="#34d399" font-size="9" font-weight="600" font-family="'Outfit', sans-serif">Cosine Matrix</text>
                    <text x="500" y="132" text-anchor="middle" fill="#64748b" font-size="9" font-family="'Outfit', sans-serif">Network Topology</text>
                </svg>
            </div>
            <div style="background: rgba(99, 102, 241, 0.05); border: 1px solid rgba(99, 102, 241, 0.2); border-radius: 12px; padding: 1rem; margin-top: 1.5rem;">
                <p style="color: #818CF8; font-size: 0.85rem; font-weight: 600; margin: 0 0 4px 0;">💡 Quick Start Tip:</p>
                <p style="color: #94A3B8; font-size: 0.8rem; margin: 0; line-height: 1.4;">
                    Click the primary <strong>⚡ Execute AI Analysis</strong> button in the sidebar right now to process our default multilingual records and see the dashboard populate dynamically!
                </p>
            </div>
        </div>
        """)
        
    with welcome_cols[1]:
        render_html("""
        <div class="welcome-section">
            <h3 class="welcome-heading">⚙️ Platform Core Capabilities</h3>
            
            <div class="welcome-feature-card">
                <div class="feature-icon">🌐</div>
                <div class="feature-text">
                    <h4>Multilingual Support & Translation</h4>
                    <p>Optionally translates non-English text via external Google Translate (opt-in consent required; do not submit confidential data) before computing similarity vectors.</p>
                </div>
            </div>
            
            <div class="welcome-feature-card">
                <div class="feature-icon">🧠</div>
                <div class="feature-text">
                    <h4>Contextual Neural Embeddings</h4>
                    <p>Uses Sentence-BERT (MiniLM) models to match documents by concepts rather than superficial word overlap.</p>
                </div>
            </div>
            
            <div class="welcome-feature-card">
                <div class="feature-icon">🕸️</div>
                <div class="feature-text">
                    <h4>Topology Cluster Visualizer</h4>
                    <p>Converts similarity matrices into custom interactive Network Graphs with physics engines and zoom levels.</p>
                </div>
            </div>
            
            <div class="welcome-feature-card">
                <div class="feature-icon">📋</div>
                <div class="feature-text">
                    <h4>Diagnostic Match Metrics</h4>
                    <p>Computes word overlaps, critical duplicates, and full cosine matrices for deep tabular inspection.</p>
                </div>
            </div>
        </div>
        """)