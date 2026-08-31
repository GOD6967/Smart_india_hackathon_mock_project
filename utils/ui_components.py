"""
UI Components — Reusable Streamlit widgets and custom CSS for the
AI-Based Fake Identity & Document Screening System.
"""

import streamlit as st


def inject_custom_css():
    """Inject the full custom CSS theme into the Streamlit app."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_header():
    """Render the main application header with branding."""
    st.markdown(
        """
        <div class="main-header">
            <div class="header-icon">🛡️</div>
            <h1 class="header-title">AI Document Screening System</h1>
            <p class="header-subtitle">
                Intelligent Border Security — Identity Verification & Forgery Detection
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_module_header(icon: str, title: str, description: str):
    """Render a module section header with icon and description."""
    st.markdown(
        f"""
        <div class="module-header">
            <span class="module-icon">{icon}</span>
            <div>
                <h2 class="module-title">{title}</h2>
                <p class="module-desc">{description}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, status: str = "neutral"):
    """Render a glassmorphism metric card.

    Parameters
    ----------
    status : str
        One of "success", "warning", "danger", "neutral".
    """
    color_map = {
        "success": "#00d4aa",
        "warning": "#f0a500",
        "danger": "#ff4757",
        "neutral": "#7c8db5",
    }
    color = color_map.get(status, color_map["neutral"])
    return f"""
    <div class="metric-card" style="border-left: 4px solid {color};">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color: {color};">{value}</div>
    </div>
    """


def render_status_badge(text: str, status: str = "neutral") -> str:
    """Return HTML for a colored status badge.

    Parameters
    ----------
    status : str
        One of "pass", "warn", "fail", "neutral".
    """
    config = {
        "pass": {"bg": "rgba(0,212,170,0.15)", "color": "#00d4aa", "icon": "✅"},
        "warn": {"bg": "rgba(240,165,0,0.15)", "color": "#f0a500", "icon": "⚠️"},
        "fail": {"bg": "rgba(255,71,87,0.15)", "color": "#ff4757", "icon": "❌"},
        "neutral": {"bg": "rgba(124,141,181,0.15)", "color": "#7c8db5", "icon": "ℹ️"},
    }
    c = config.get(status, config["neutral"])
    return (
        f'<span class="status-badge" style="background:{c["bg"]};color:{c["color"]};">'
        f'{c["icon"]} {text}</span>'
    )


def render_risk_gauge(score: int) -> str:
    """Return HTML/CSS for an animated circular risk gauge.

    Parameters
    ----------
    score : int
        Risk score between 0 and 100.
    """
    if score <= 30:
        color = "#00d4aa"
        level = "LOW RISK"
        glow = "0 0 30px rgba(0,212,170,0.4)"
    elif score <= 60:
        color = "#f0a500"
        level = "MEDIUM RISK"
        glow = "0 0 30px rgba(240,165,0,0.4)"
    else:
        color = "#ff4757"
        level = "HIGH RISK"
        glow = "0 0 30px rgba(255,71,87,0.4)"

    # The circle has a circumference of 2*pi*54 ≈ 339.3
    circumference = 339.3
    offset = circumference - (score / 100) * circumference

    return f"""
    <div class="risk-gauge-container">
        <svg class="risk-gauge" viewBox="0 0 120 120">
            <circle class="gauge-bg" cx="60" cy="60" r="54"
                    stroke="#1e2640" stroke-width="10" fill="none"/>
            <circle class="gauge-fill" cx="60" cy="60" r="54"
                    stroke="{color}" stroke-width="10" fill="none"
                    stroke-dasharray="{circumference}"
                    stroke-dashoffset="{offset}"
                    stroke-linecap="round"
                    style="filter: drop-shadow({glow});
                           transition: stroke-dashoffset 1.5s ease-out;"/>
            <text x="60" y="55" text-anchor="middle"
                  fill="{color}" font-size="24" font-weight="700"
                  font-family="'Inter', sans-serif">{score}</text>
            <text x="60" y="72" text-anchor="middle"
                  fill="#7c8db5" font-size="8"
                  font-family="'Inter', sans-serif">/ 100</text>
        </svg>
        <div class="risk-level" style="color:{color};">{level}</div>
    </div>
    """


def render_glass_card(content_html: str, extra_class: str = "") -> str:
    """Wrap content in a glassmorphism card."""
    return f'<div class="glass-card {extra_class}">{content_html}</div>'


def render_extracted_field(label: str, value: str, confidence: float = None) -> str:
    """Render an extracted OCR field row."""
    conf_html = ""
    if confidence is not None:
        pct = int(confidence * 100)
        color = "#00d4aa" if pct >= 80 else "#f0a500" if pct >= 50 else "#ff4757"
        conf_html = (
            f'<span class="field-confidence" style="color:{color};">'
            f"{pct}%</span>"
        )
    return f"""
    <div class="field-row">
        <span class="field-label">{label}</span>
        <span class="field-value">{value}</span>
        {conf_html}
    </div>
    """


# ---------------------------------------------------------------------------
# Master CSS
# ---------------------------------------------------------------------------
_CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ---- Global ---- */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #111827 50%, #0f172a 100%);
    }

    /* Hide default streamlit header & footer */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}

    /* ---- Main Header ---- */
    .main-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem;
        margin-bottom: 1.5rem;
    }
    .header-icon {
        font-size: 3.5rem;
        margin-bottom: 0.5rem;
        animation: pulse-glow 2s ease-in-out infinite;
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d4aa 0%, #00b4d8 50%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        color: #7c8db5;
        font-size: 1rem;
        font-weight: 400;
        margin-top: 0.4rem;
    }

    @keyframes pulse-glow {
        0%, 100% { transform: scale(1); filter: drop-shadow(0 0 8px rgba(0,212,170,0.3)); }
        50% { transform: scale(1.08); filter: drop-shadow(0 0 20px rgba(0,212,170,0.6)); }
    }

    /* ---- Module Header ---- */
    .module-header {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding: 1rem 0 0.5rem;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid rgba(124,141,181,0.15);
    }
    .module-icon { font-size: 2rem; }
    .module-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #e0e0e0;
        margin: 0;
    }
    .module-desc {
        color: #7c8db5;
        font-size: 0.85rem;
        margin: 0.2rem 0 0;
    }

    /* ---- Glass Card ---- */
    .glass-card {
        background: rgba(26, 31, 46, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(124,141,181,0.12);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }

    /* ---- Metric Card ---- */
    .metric-card {
        background: rgba(26, 31, 46, 0.6);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(124,141,181,0.1);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.6rem;
    }
    .metric-label {
        color: #7c8db5;
        font-size: 0.75rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.3rem;
        font-weight: 700;
    }

    /* ---- Status Badge ---- */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem;
    }

    /* ---- Risk Gauge ---- */
    .risk-gauge-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 1.5rem;
    }
    .risk-gauge {
        width: 180px;
        height: 180px;
        transform: rotate(-90deg);
    }
    .gauge-fill {
        animation: gauge-anim 1.5s ease-out forwards;
    }
    @keyframes gauge-anim {
        from { stroke-dashoffset: 339.3; }
    }
    .risk-level {
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 0.8rem;
        letter-spacing: 2px;
    }

    /* ---- Field Row (OCR) ---- */
    .field-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.6rem 1rem;
        margin-bottom: 0.4rem;
        background: rgba(15,23,42,0.5);
        border-radius: 8px;
        border-left: 3px solid rgba(0,212,170,0.3);
        transition: background 0.2s ease;
    }
    .field-row:hover {
        background: rgba(15,23,42,0.8);
    }
    .field-label {
        color: #7c8db5;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        min-width: 120px;
    }
    .field-value {
        color: #e0e0e0;
        font-size: 0.95rem;
        font-weight: 500;
        flex: 1;
        text-align: right;
        margin-right: 0.8rem;
    }
    .field-confidence {
        font-size: 0.75rem;
        font-weight: 700;
        min-width: 40px;
        text-align: right;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #0f172a 100%) !important;
        border-right: 1px solid rgba(124,141,181,0.1) !important;
    }
    section[data-testid="stSidebar"] .stRadio > label {
        color: #e0e0e0 !important;
    }

    /* ---- Tabs ---- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(26, 31, 46, 0.5);
        border-radius: 12px;
        padding: 0.3rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #7c8db5;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(0,212,170,0.15) !important;
        color: #00d4aa !important;
    }

    /* ---- File Uploader ---- */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(0,212,170,0.3);
        border-radius: 12px;
        padding: 1rem;
        transition: border-color 0.3s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(0,212,170,0.6);
    }

    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(135deg, #00d4aa 0%, #00b4d8 100%) !important;
        color: #0a0e1a !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        transition: all 0.3s ease !important;
        letter-spacing: 0.5px;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0,212,170,0.35) !important;
    }

    /* ---- Divider ---- */
    .section-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,212,170,0.3), transparent);
        margin: 1.5rem 0;
    }

    /* ---- Sidebar Nav Item ---- */
    .nav-item {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.7rem 1rem;
        border-radius: 10px;
        margin-bottom: 0.3rem;
        color: #7c8db5;
        font-weight: 500;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    .nav-item:hover {
        background: rgba(0,212,170,0.1);
        color: #00d4aa;
    }
    .nav-item.active {
        background: rgba(0,212,170,0.15);
        color: #00d4aa;
        font-weight: 600;
    }

    /* ---- Responsive ---- */
    @media (max-width: 768px) {
        .header-title { font-size: 1.5rem; }
        .risk-gauge { width: 140px; height: 140px; }
        .field-row { flex-wrap: wrap; }
        .field-value { text-align: left; margin-right: 0; }
    }

    /* ---- Scrollbar ---- */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #111827; }
    ::-webkit-scrollbar-thumb {
        background: rgba(0,212,170,0.3);
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(0,212,170,0.5); }

    /* ---- Report Card ---- */
    .report-card {
        background: rgba(26, 31, 46, 0.8);
        border: 1px solid rgba(124,141,181,0.15);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
    }
    .report-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #00d4aa;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(0,212,170,0.2);
    }
</style>
"""
