import streamlit as st
import pandas as pd
import re
import fitz
import json
from deep_translator import GoogleTranslator
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import yake
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import textwrap

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="DupDetector AI | Enterprise Semantic Analytics Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CACHED AI RESOURCES
@st.cache_resource
def load_transformer_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_transformer_model()

# 3. GLOBAL HTML RENDER ENGINE (Prevents markdown code-block escapes)
def render_html(html_str):
    """
    Cleans leading/trailing whitespace from each line and filters empty lines
    to prevent the Streamlit Markdown engine from treating HTML tags as
    indented code blocks.
    """
    lines = [line.strip() for line in html_str.split("\n")]
    cleaned_lines = [line for line in lines if line]
    cleaned_html = " ".join(cleaned_lines)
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
def clean_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def safe_translate(text):
    try:
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        if translated is None or not isinstance(translated, str) or not translated.strip():
            return text
        return translated
    except:
        return text

def extract_keywords(text):
    kw_extractor = yake.KeywordExtractor(lan="en", top=3)
    keywords = kw_extractor.extract_keywords(text)
    return [kw[0] for kw in keywords]

def create_graph(data, similarity_matrix, threshold, height=520):
    G = nx.Graph()

    for i, text in enumerate(data):
        label_text = str(text)
        if len(label_text) > 30:
            label_text = label_text[:27] + "..."
        # Pass the Outfit font and clean styling to elements directly
        G.add_node(i, label=label_text, title=str(text))

    for i in range(len(data)):
        for j in range(i+1, len(data)):
            score = float(similarity_matrix[i][j])
            if score > threshold:
                G.add_edge(i, j, weight=float(round(score, 2)), title=f"Cosine Similarity: {score:.2f}")

    # Set PyVis configurations aligning to modern dark layout
    net = Network(height=f"{height}px", width="100%", bgcolor="#070A10", font_color="#E2E8F0")
    net.from_nx(G)
    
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
            "smooth": {
                "enabled": True,
                "type": "dynamic"
            }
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
            }
        }
    }
    net.set_options(json.dumps(options))
    net.save_graph("graph.html")
    return "graph.html"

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
            data = [d.strip() for d in user_input.split("\n") if d.strip()]
            
    elif option == "CSV Spreadsheet":
        render_html("""
        <div class="input-card-header">
            <h4>Structured Spreadsheet Channel</h4>
            <p>Upload CSV table (first column parsed):</p>
        </div>
        """)
        file = st.file_uploader("Upload CSV File", type=["csv"], label_visibility="collapsed")
        if file:
            df = pd.read_csv(file)
            data = df.iloc[:, 0].dropna().astype(str).tolist()
            st.success(f"✓ Loaded {len(data)} rows successfully")
            
    elif option == "PDF Document":
        render_html("""
        <div class="input-card-header">
            <h4>PDF Document Reader</h4>
            <p>Upload PDF file to extract line records:</p>
        </div>
        """)
        file = st.file_uploader("Upload PDF File", type=["pdf"], label_visibility="collapsed")
        if file:
            pdf = fitz.open(stream=file.read(), filetype="pdf")
            text_data = []
            for page in pdf:
                text_data.extend(page.get_text().split("\n"))
            data = [t.strip() for t in text_data if t.strip()]
            st.success(f"✓ Extracted {len(data)} document elements")

    st.markdown("<hr style='border-color: rgba(255,255,255,0.05); margin: 1.8rem 0 1.2rem 0;'>", unsafe_allow_html=True)
    st.subheader("🎚️ Model Parameters")
    threshold = st.slider("Similarity Cutoff Threshold", min_value=0.0, max_value=1.0, value=0.75, step=0.05)
    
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
if 'cleaned_data' not in st.session_state:
    st.session_state['cleaned_data'] = None
if 'original_data' not in st.session_state:
    st.session_state['original_data'] = None
if 'keywords' not in st.session_state:
    st.session_state['keywords'] = {}

# 8. EXECUTE PIPELINE OR RENDER INITIAL STATE
if run_pipeline:
    if not data:
        st.warning("⚠️ Input channel is empty. Please feed records or upload documents in the sidebar.")
    else:
        with st.status("Executing De-duplication Pipeline...", expanded=True) as status_indicator:
            cleaned_data = []
            original_data = []
            
            status_indicator.write("🔄 Translating and normalising input channels...")
            # Step A: Multilingual Translation and syntactic cleaning
            for item in data:
                translated = safe_translate(item)
                cleaned = clean_text(translated)
                if len(cleaned) > 2:
                    cleaned_data.append(cleaned)
                    original_data.append(item)
            
            if not cleaned_data:
                st.error("No valid records remain after syntactic cleaning.")
                status_indicator.update(label="Pipeline Execution Failed", state="error")
            else:
                status_indicator.write("🧼 Cleaning duplicate nodes...")
                # Step B: Remove absolute duplicates safely
                unique_pairs = list(dict.fromkeys(zip(original_data, cleaned_data)))
                original_data, cleaned_data = zip(*unique_pairs)
                original_data = list(original_data)
                cleaned_data = list(cleaned_data)
                
                status_indicator.write("🧠 Generating S-BERT neural embeddings (384-dimensional)...")
                # Step C: Load sentence BERT Embeddings & Cosine Matrix
                embeddings = model.encode(cleaned_data)
                
                status_indicator.write("📊 Computing cosine similarity matrices...")
                similarity_matrix = cosine_similarity(embeddings)
                
                status_indicator.write("🔑 Extracting semantic keywords via YAKE...")
                # Step D: Pre-extract keywords for each unique item via YAKE
                item_keywords = {}
                for idx, text in enumerate(cleaned_data):
                    item_keywords[idx] = extract_keywords(text)
                
                # Update Session State variables
                st.session_state['embeddings'] = embeddings
                st.session_state['similarity_matrix'] = similarity_matrix
                st.session_state['cleaned_data'] = cleaned_data
                st.session_state['original_data'] = original_data
                st.session_state['keywords'] = item_keywords
                st.session_state['run_id'] += 1
                
                status_indicator.update(label="✓ AI Pipeline Complete!", state="complete", expanded=False)

# RENDER ANALYTICS IF PRE-COMPUTED STATE IS DETECTED
if st.session_state['similarity_matrix'] is not None:
    original_data = st.session_state['original_data']
    cleaned_data = st.session_state['cleaned_data']
    similarity_matrix = st.session_state['similarity_matrix']
    item_keywords = st.session_state['keywords']
    
    # 9. COMPUTE DYNAMIC CLUSTERS & METRICS AT SPECIFIED THRESHOLD
    visited = set()
    groups = []
    
    for i in range(len(cleaned_data)):
        if i in visited:
            continue
        group = [i]
        for j in range(i+1, len(cleaned_data)):
            if similarity_matrix[i][j] > threshold:
                group.append(j)
                visited.add(j)
        if len(group) > 1:
            groups.append(group)
            
    # Calculate key descriptive metrics
    total_records = len(original_data)
    total_groups = len(groups)
    
    total_matches = 0
    detailed_pairs = []
    for i in range(len(cleaned_data)):
        for j in range(i+1, len(cleaned_data)):
            score = float(similarity_matrix[i][j])
            if score > threshold:
                total_matches += 1
                detailed_pairs.append((i, j, score))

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
        render_html("<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>Below are clusters of records sharing semantic similarity levels above the set cutoff parameter.</p>")
        
        if not groups:
            st.info("No duplicate groups found with the current similarity cutoff threshold. Try adjusting the parameter slider in the sidebar.")
        else:
            for idx, group in enumerate(groups):
                # Gather keywords from all items in this cluster
                all_group_kws = []
                for node_idx in group:
                    all_group_kws.extend(item_keywords[node_idx])
                unique_group_kws = list(set(all_group_kws))[:5]
                
                badge_elements = "".join([f'<span class="keyword-badge">#{kw}</span>' for kw in unique_group_kws])
                group_items_html = "".join([f'<div class="group-item">• {original_data[i]}</div>' for i in group])
                
                render_html(f"""
                <div class="group-card">
                    <div class="group-title">
                        <span style="color:#6366F1;">📦</span> Group {idx+1} <span style="font-size:0.8rem; font-weight:400; color:#64748B; margin-left:10px;">({len(group)} matching items)</span>
                    </div>
                    {group_items_html}
                    <div class="badge-container">
                        {badge_elements}
                    </div>
                </div>
                """)
                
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
        
        # Re-generate Graph HTML using dynamic settings
        graph_file = create_graph(original_data, similarity_matrix, threshold, height=graph_height)
        
        # Inject custom styles/fonts inside the iframe for cohesive design
        with open(graph_file, "r", encoding="utf-8") as f:
            graph_html = f.read()
        font_link = '<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">'
        graph_html = graph_html.replace("</head>", f"{font_link}</head>")
        
        components.html(graph_html, height=graph_height + 10)
        
    # TAB 3: DETAILED MATCHED PAIRS
    with tab3:
        render_html("<h3 style='color:#F8FAFC; margin-top:1.5rem; font-weight:700;'>Diagnostic Match Logs</h3>")
        render_html("<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>A diagnostic log listing overlapping words and similarity strength levels between matched records.</p>")
        
        if not detailed_pairs:
            st.info("No connections detected.")
        else:
            for idx, (i, j, score) in enumerate(detailed_pairs):
                # Compute overlapping lexical tokens
                words1 = set(cleaned_data[i].split())
                words2 = set(cleaned_data[j].split())
                common_tokens = words1.intersection(words2)
                common_str = ", ".join(common_tokens) if common_tokens else "None (Pure Semantic Match)"
                
                if score >= 0.9:
                    badge_style = "badge-high"
                    level_text = "CRITICAL"
                elif score >= 0.8:
                    badge_style = "badge-medium"
                    level_text = "MODERATE"
                else:
                    badge_style = "badge-low"
                    level_text = "LOW"
                    
                render_html(f"""
                <div class="match-card">
                    <div class="match-header">
                        <span style="font-weight:600; color:#818CF8; font-size:0.95rem;">Match #{idx+1}</span>
                        <span class="match-badge {badge_style}">{level_text} ({score:.2f})</span>
                    </div>
                    <div class="match-text-container">
                        <div style="margin-bottom:0.4rem;"><strong style="color:#64748B;">A:</strong> {original_data[i]}</div>
                        <div><strong style="color:#64748B;">B:</strong> {original_data[j]}</div>
                        <div style="margin-top:0.8rem; font-size:0.85rem; color:#64748B;">
                            <strong style="color:#94A3B8;">Overlap terms:</strong> <span style="color:#94A3B8;">{common_str}</span>
                        </div>
                    </div>
                </div>
                """)
                
    # TAB 4: COSINE MATRIX HEATMAP
    with tab4:
        render_html("<h3 style='color:#F8FAFC; margin-top:1.5rem; font-weight:700;'>Raw Cosine Similarity Matrix</h3>")
        render_html("<p style='color:#94A3B8; font-size:0.95rem; margin-bottom:1.5rem;'>Raw vectors representing exact cosine scores calculated between all parsed records.</p>")
        
        matrix_labels = [f"Item {idx} ({text[:25]}...)" if len(text) > 25 else f"Item {idx} ({text})" for idx, text in enumerate(original_data)]
        df_matrix = pd.DataFrame(similarity_matrix, columns=matrix_labels, index=matrix_labels)
        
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
                    <p>Syntactically detects and normalizes non-English text automatically before computing similarity vectors.</p>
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