"""
AI-Based Fake Identity & Document Screening System
===================================================
Main Streamlit application with multi-page navigation, unified dashboard,
and individual module views.
"""

from __future__ import annotations

import io
import time
from typing import Dict, Optional

import numpy as np
import streamlit as st
from PIL import Image

from modules.ocr_extraction import extract_document, ExtractionResult
from modules.document_validation import validate_document, ValidationResult
from modules.tampering_detection import detect_tampering, TamperingResult
from modules.face_verification import (
    verify_faces,
    detect_faces,
    draw_face_boxes,
    VerificationResult,
)
from utils.risk_scoring import ModuleResult, calculate_risk_score, RiskReport
from utils.ui_components import (
    inject_custom_css,
    render_header,
    render_module_header,
    render_metric_card,
    render_status_badge,
    render_risk_gauge,
    render_glass_card,
    render_extracted_field,
)


# ── Page Config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Document Screening System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


# ── Session State Init ──────────────────────────────────────────────────
def _init_state():
    defaults = {
        "doc_image": None,
        "live_image": None,
        "ocr_result": None,
        "validation_result": None,
        "tampering_result": None,
        "face_result": None,
        "risk_report": None,
        "doc_type": "auto",
        "analysis_complete": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Sidebar ─────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding:1rem 0;">
                <span style="font-size:2.5rem;">🛡️</span>
                <h3 style="margin:0.3rem 0; color:#00d4aa; font-weight:800;">
                    DocShield AI
                </h3>
                <p style="color:#7c8db5; font-size:0.75rem; margin:0;">
                    Border Security Platform v1.0
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            [
                "🏠  Dashboard",
                "📝  OCR Extraction",
                "✅  Document Validation",
                "🔍  Tampering Detection",
                "👤  Face Verification",
            ],
            label_visibility="collapsed",
        )

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        st.markdown(
            '<p style="color:#7c8db5; font-size:0.75rem; font-weight:600; '
            'text-transform:uppercase; letter-spacing:1px;">Document Settings</p>',
            unsafe_allow_html=True,
        )

        doc_type = st.selectbox(
            "Document Type",
            ["auto", "passport", "visa", "national_id", "driving_license", "permit"],
            format_func=lambda x: {
                "auto": "🔄 Auto-Detect",
                "passport": "📕 Passport",
                "visa": "📋 Visa",
                "national_id": "🪪 National ID",
                "driving_license": "🚗 Driving License",
                "permit": "📄 Permit",
            }.get(x, x),
        )
        st.session_state.doc_type = doc_type

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # Quick stats
        if st.session_state.risk_report:
            rr = st.session_state.risk_report
            st.markdown(
                f"""
                <div style="text-align:center; padding:0.5rem;">
                    <p style="color:#7c8db5; font-size:0.7rem; text-transform:uppercase;
                       letter-spacing:1px; margin-bottom:0.5rem;">Current Risk Level</p>
                    <div style="font-size:2rem; font-weight:800; color:{rr.risk_color};">
                        {rr.overall_score}
                    </div>
                    <p style="color:{rr.risk_color}; font-size:0.8rem; font-weight:700;
                       letter-spacing:2px;">{rr.risk_level}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        if st.button("🗑️  Clear All Data", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            _init_state()
            st.rerun()

    return page


page = render_sidebar()


# ── Page Router ─────────────────────────────────────────────────────────
def main():
    if "Dashboard" in page:
        page_dashboard()
    elif "OCR" in page:
        page_ocr()
    elif "Validation" in page:
        page_validation()
    elif "Tampering" in page:
        page_tampering()
    elif "Face" in page:
        page_face()


# =====================================================================
#  DASHBOARD
# =====================================================================
def page_dashboard():
    render_header()

    # ── Upload Section ──────────────────────────────────────────────
    st.markdown(
        render_glass_card(
            '<p style="color:#00d4aa; font-weight:700; font-size:1.1rem; margin:0 0 0.5rem;">'
            "📤 Upload Document</p>"
            '<p style="color:#7c8db5; font-size:0.85rem; margin:0;">'
            "Upload an identity document to run the full screening pipeline</p>"
        ),
        unsafe_allow_html=True,
    )

    col_upload, col_cam = st.columns(2)

    with col_upload:
        uploaded = st.file_uploader(
            "Upload Document Image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            key="doc_upload",
            help="Supported formats: JPG, PNG, BMP, TIFF",
        )
        if uploaded:
            st.session_state.doc_image = Image.open(uploaded)
            st.image(
                st.session_state.doc_image,
                caption="Uploaded Document",
                use_container_width=True,
            )

    with col_cam:
        st.markdown(
            '<p style="color:#7c8db5; font-size:0.85rem;">📷 Live Face Capture '
            "(for face verification)</p>",
            unsafe_allow_html=True,
        )
        cam_input = st.camera_input("Capture your face", key="cam_capture")
        if cam_input:
            st.session_state.live_image = Image.open(cam_input)

        # Fallback: file upload for face
        face_upload = st.file_uploader(
            "Or upload a selfie/photo",
            type=["jpg", "jpeg", "png"],
            key="face_upload",
        )
        if face_upload:
            st.session_state.live_image = Image.open(face_upload)

    # ── Run Analysis ────────────────────────────────────────────────
    st.markdown("")
    if st.session_state.doc_image is not None:
        if st.button("🚀  Run Full Analysis", use_container_width=True, type="primary"):
            _run_full_analysis()

    # ── Results ─────────────────────────────────────────────────────
    if st.session_state.analysis_complete:
        _render_dashboard_results()


def _run_full_analysis():
    """Execute all 4 modules sequentially with progress feedback."""
    doc = st.session_state.doc_image
    progress = st.progress(0, text="Initializing analysis...")

    # Module 1: OCR
    progress.progress(10, text="📝 Running OCR Extraction...")
    ocr_result = extract_document(doc, st.session_state.doc_type)
    st.session_state.ocr_result = ocr_result
    time.sleep(0.3)

    # Module 2: Validation
    progress.progress(35, text="✅ Validating document data...")
    val_result = validate_document(
        ocr_result.fields,
        st.session_state.doc_type
        if st.session_state.doc_type != "auto"
        else ocr_result.doc_type_detected.lower().replace(" ", "_"),
        ocr_result.mrz_lines,
    )
    st.session_state.validation_result = val_result
    time.sleep(0.3)

    # Module 3: Tampering
    progress.progress(55, text="🔍 Analyzing for tampering...")
    tamp_result = detect_tampering(doc)
    st.session_state.tampering_result = tamp_result
    time.sleep(0.3)

    # Module 4: Face Verification
    face_result = None
    if st.session_state.live_image is not None:
        progress.progress(75, text="👤 Verifying face...")
        face_result = verify_faces(doc, st.session_state.live_image)
        st.session_state.face_result = face_result
    else:
        progress.progress(75, text="👤 Skipping face verification (no live capture)...")
    time.sleep(0.3)

    # Risk Score
    progress.progress(90, text="📊 Calculating risk score...")
    module_results: Dict[str, ModuleResult] = {}

    # OCR risk: invert confidence (low confidence = high risk)
    ocr_risk = max(0, (1 - ocr_result.overall_confidence) * 100)
    module_results["ocr_extraction"] = ModuleResult(
        "OCR Extraction",
        ocr_risk,
        flags=[f"Low OCR confidence ({ocr_result.overall_confidence:.0%})"]
        if ocr_result.overall_confidence < 0.7
        else [],
    )

    module_results["document_validation"] = ModuleResult(
        "Document Validation",
        val_result.risk_score,
        flags=[c.message for c in val_result.checks if c.status == "FAIL"],
    )

    module_results["tampering_detection"] = ModuleResult(
        "Tampering Detection",
        tamp_result.overall_score,
        flags=tamp_result.flags,
    )

    if face_result:
        module_results["face_verification"] = ModuleResult(
            "Face Verification",
            face_result.risk_score,
            flags=[face_result.detail] if face_result.status != "MATCH" else [],
        )

    risk_report = calculate_risk_score(module_results)
    st.session_state.risk_report = risk_report
    st.session_state.analysis_complete = True

    progress.progress(100, text="✅ Analysis complete!")
    time.sleep(0.5)
    progress.empty()
    st.rerun()


def _render_dashboard_results():
    """Render the unified dashboard results view."""
    rr: RiskReport = st.session_state.risk_report

    # ── Risk Gauge ──────────────────────────────────────────────────
    col_gauge, col_summary = st.columns([1, 2])

    with col_gauge:
        st.markdown(render_risk_gauge(rr.overall_score), unsafe_allow_html=True)

    with col_summary:
        st.markdown(
            render_glass_card(
                f"""
                <p style="color:#00d4aa; font-weight:700; font-size:1.1rem;
                   margin:0 0 1rem;">📊 Risk Assessment Summary</p>
                """
                + "".join(
                    render_metric_card(
                        _module_label(k),
                        f"{v:.0f}/100",
                        "success" if v <= 30 else "warning" if v <= 60 else "danger",
                    )
                    for k, v in rr.module_scores.items()
                )
            ),
            unsafe_allow_html=True,
        )

    # ── Flags ───────────────────────────────────────────────────────
    if rr.flags:
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            render_glass_card(
                '<p style="color:#ff4757; font-weight:700; font-size:1.1rem; '
                'margin:0 0 0.8rem;">🚩 Flags Raised</p>'
                + "".join(
                    f'<div style="padding:0.4rem 0; color:#e0e0e0; font-size:0.85rem;">'
                    f"• {flag}</div>"
                    for flag in rr.flags
                )
            ),
            unsafe_allow_html=True,
        )

    # ── Module Tabs ─────────────────────────────────────────────────
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 OCR Results",
        "✅ Validation",
        "🔍 Tampering",
        "👤 Face Match",
    ])

    with tab1:
        _render_ocr_results()

    with tab2:
        _render_validation_results()

    with tab3:
        _render_tampering_results()

    with tab4:
        _render_face_results()


# =====================================================================
#  MODULE PAGES
# =====================================================================
def page_ocr():
    render_module_header(
        "📝", "OCR Extraction",
        "Automatically extract all relevant information from identity documents",
    )

    uploaded = st.file_uploader(
        "Upload Document Image",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        key="ocr_upload",
    )
    if uploaded:
        image = Image.open(uploaded)
        st.session_state.doc_image = image

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded Document", use_container_width=True)

        with col2:
            if st.button("📝 Extract Text", use_container_width=True, type="primary"):
                with st.spinner("Running OCR..."):
                    result = extract_document(image, st.session_state.doc_type)
                    st.session_state.ocr_result = result

        if st.session_state.ocr_result:
            _render_ocr_results()


def page_validation():
    render_module_header(
        "✅", "Document Validation",
        "Verify extracted information against official document standards",
    )

    if not st.session_state.ocr_result:
        st.warning("⚠️ Please run OCR Extraction first (Dashboard or OCR module).")
        return

    if st.button("✅ Run Validation", use_container_width=True, type="primary"):
        with st.spinner("Validating..."):
            ocr = st.session_state.ocr_result
            doc_t = (
                st.session_state.doc_type
                if st.session_state.doc_type != "auto"
                else ocr.doc_type_detected.lower().replace(" ", "_")
            )
            result = validate_document(ocr.fields, doc_t, ocr.mrz_lines)
            st.session_state.validation_result = result

    if st.session_state.validation_result:
        _render_validation_results()


def page_tampering():
    render_module_header(
        "🔍", "Tampering Detection",
        "Detect digitally or physically altered documents using forensic analysis",
    )

    uploaded = st.file_uploader(
        "Upload Document Image",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        key="tamper_upload",
    )
    if uploaded:
        image = Image.open(uploaded)
        st.session_state.doc_image = image
        st.image(image, caption="Uploaded Document", use_container_width=True)

        if st.button("🔍 Analyze Tampering", use_container_width=True, type="primary"):
            with st.spinner("Analyzing document for tampering..."):
                result = detect_tampering(image)
                st.session_state.tampering_result = result

    if st.session_state.tampering_result:
        _render_tampering_results()


def page_face():
    render_module_header(
        "👤", "Face Verification",
        "Ensure document owner matches the presented individual",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            '<p style="color:#7c8db5; font-weight:600;">📄 Document Photo</p>',
            unsafe_allow_html=True,
        )
        doc_up = st.file_uploader(
            "Upload document with photo",
            type=["jpg", "jpeg", "png"],
            key="face_doc_upload",
        )
        if doc_up:
            st.session_state.doc_image = Image.open(doc_up)
            st.image(
                st.session_state.doc_image,
                caption="Document",
                use_container_width=True,
            )

    with col2:
        st.markdown(
            '<p style="color:#7c8db5; font-weight:600;">📷 Live Capture</p>',
            unsafe_allow_html=True,
        )
        cam = st.camera_input("Take a photo", key="face_cam")
        if cam:
            st.session_state.live_image = Image.open(cam)

        face_up = st.file_uploader(
            "Or upload a selfie",
            type=["jpg", "jpeg", "png"],
            key="face_selfie_upload",
        )
        if face_up:
            st.session_state.live_image = Image.open(face_up)

    if st.session_state.doc_image and st.session_state.live_image:
        if st.button("👤 Verify Identity", use_container_width=True, type="primary"):
            with st.spinner("Comparing faces..."):
                result = verify_faces(
                    st.session_state.doc_image,
                    st.session_state.live_image,
                )
                st.session_state.face_result = result

    if st.session_state.face_result:
        _render_face_results()


# =====================================================================
#  RESULT RENDERERS
# =====================================================================
def _render_ocr_results():
    """Render Module 1 results."""
    ocr: ExtractionResult = st.session_state.ocr_result
    if not ocr:
        st.info("No OCR results available yet.")
        return

    # Header stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            render_metric_card(
                "Document Type", ocr.doc_type_detected,
                "success" if ocr.doc_type_detected != "Unknown" else "warning",
            ),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_metric_card(
                "OCR Confidence",
                f"{ocr.overall_confidence:.0%}",
                "success" if ocr.overall_confidence >= 0.8
                else "warning" if ocr.overall_confidence >= 0.5
                else "danger",
            ),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card(
                "Fields Extracted",
                str(len(ocr.fields)),
                "success" if len(ocr.fields) >= 4 else "warning",
            ),
            unsafe_allow_html=True,
        )

    # Extracted fields
    if ocr.fields:
        st.markdown(
            render_glass_card(
                '<p style="color:#00d4aa; font-weight:700; margin:0 0 0.8rem;">'
                "📋 Extracted Fields</p>"
                + "".join(
                    render_extracted_field(f.label, f.value, f.confidence)
                    for f in ocr.fields
                )
            ),
            unsafe_allow_html=True,
        )

    # MRZ
    if ocr.mrz_lines:
        st.markdown(
            render_glass_card(
                '<p style="color:#00d4aa; font-weight:700; margin:0 0 0.5rem;">'
                "🔤 Machine Readable Zone (MRZ)</p>"
                + "".join(
                    f'<code style="display:block; background:#0f172a; color:#00d4aa; '
                    f'padding:0.4rem 0.8rem; margin:0.2rem 0; border-radius:6px; '
                    f'font-family:monospace; font-size:0.85rem; letter-spacing:1px;">'
                    f"{line}</code>"
                    for line in ocr.mrz_lines
                )
            ),
            unsafe_allow_html=True,
        )

    # Raw text (expandable)
    with st.expander("📄 Raw OCR Text"):
        st.code(ocr.raw_text, language=None)


def _render_validation_results():
    """Render Module 2 results."""
    val: ValidationResult = st.session_state.validation_result
    if not val:
        st.info("No validation results available yet.")
        return

    # Summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            render_metric_card("Total Checks", str(len(val.checks)), "neutral"),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_metric_card("Passed", str(val.passed), "success"),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card("Warnings", str(val.warnings), "warning"),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_metric_card("Failures", str(val.failures), "danger"),
            unsafe_allow_html=True,
        )

    # Individual checks
    checks_html = ""
    for check in val.checks:
        badge_status = {"PASS": "pass", "WARN": "warn", "FAIL": "fail"}.get(
            check.status, "neutral"
        )
        checks_html += f"""
        <div style="display:flex; align-items:center; justify-content:space-between;
                    padding:0.7rem 1rem; margin-bottom:0.4rem;
                    background:rgba(15,23,42,0.5); border-radius:8px;">
            <div>
                <span style="color:#e0e0e0; font-weight:600; font-size:0.9rem;">
                    {check.check_name}</span>
                <p style="color:#7c8db5; font-size:0.8rem; margin:0.2rem 0 0;">
                    {check.message}</p>
            </div>
            {render_status_badge(check.status, badge_status)}
        </div>
        """

    st.markdown(
        render_glass_card(
            '<p style="color:#00d4aa; font-weight:700; margin:0 0 0.8rem;">'
            "📋 Validation Checks</p>" + checks_html
        ),
        unsafe_allow_html=True,
    )


def _render_tampering_results():
    """Render Module 3 results."""
    tamp: TamperingResult = st.session_state.tampering_result
    if not tamp:
        st.info("No tampering analysis results available yet.")
        return

    # Overall status
    status_color = {
        "CLEAN": "#00d4aa",
        "SUSPICIOUS": "#f0a500",
        "TAMPERED": "#ff4757",
    }.get(tamp.overall_status, "#7c8db5")

    st.markdown(
        render_glass_card(
            f"""
            <div style="text-align:center;">
                <p style="color:#7c8db5; font-size:0.75rem; text-transform:uppercase;
                   letter-spacing:1px;">Overall Tampering Assessment</p>
                <p style="color:{status_color}; font-size:2rem; font-weight:800;
                   margin:0.5rem 0;">{tamp.overall_status}</p>
                <p style="color:{status_color}; font-size:1.2rem; font-weight:600;">
                    Score: {tamp.overall_score}/100</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Sub-analyses
    for analysis in tamp.analyses:
        a_color = {
            "CLEAN": "#00d4aa",
            "SUSPICIOUS": "#f0a500",
            "TAMPERED": "#ff4757",
        }.get(analysis.status, "#7c8db5")

        st.markdown(
            f"""
            <div class="glass-card" style="border-left: 4px solid {a_color};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <p style="color:#e0e0e0; font-weight:700; font-size:1rem; margin:0;">
                        {analysis.name}</p>
                    {render_status_badge(f"{analysis.status} ({analysis.score:.0f}/100)",
                                         "pass" if analysis.status == "CLEAN"
                                         else "warn" if analysis.status == "SUSPICIOUS"
                                         else "fail")}
                </div>
                <p style="color:#7c8db5; font-size:0.85rem; margin:0.5rem 0 0;">
                    {analysis.details}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if analysis.visual is not None:
            st.image(
                analysis.visual,
                caption=f"{analysis.name} — Visual Output",
                use_container_width=True,
            )


def _render_face_results():
    """Render Module 4 results."""
    face: VerificationResult = st.session_state.face_result
    if not face:
        if st.session_state.live_image is None:
            st.info("📷 No live capture provided. Use the webcam or upload a selfie to enable face verification.")
        else:
            st.info("No face verification results available yet.")
        return

    # Status banner
    status_color = {
        "MATCH": "#00d4aa",
        "MISMATCH": "#ff4757",
        "ERROR": "#f0a500",
    }.get(face.status, "#7c8db5")

    status_icon = {
        "MATCH": "✅",
        "MISMATCH": "❌",
        "ERROR": "⚠️",
    }.get(face.status, "ℹ️")

    st.markdown(
        render_glass_card(
            f"""
            <div style="text-align:center;">
                <span style="font-size:3rem;">{status_icon}</span>
                <p style="color:{status_color}; font-size:1.8rem; font-weight:800;
                   margin:0.5rem 0;">{face.status}</p>
                <p style="color:#7c8db5; font-size:0.9rem;">{face.detail}</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Face comparison side by side
    if face.doc_face is not None or face.live_face is not None:
        col1, col2 = st.columns(2)
        with col1:
            if face.doc_face is not None:
                st.image(face.doc_face, caption="Document Face", use_container_width=True)
            else:
                st.info("No face detected in document")
        with col2:
            if face.live_face is not None:
                st.image(face.live_face, caption="Live Capture Face", use_container_width=True)
            else:
                st.info("No face detected in live capture")

    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            render_metric_card(
                "Match Confidence",
                f"{face.confidence:.1f}%",
                "success" if face.confidence >= 70
                else "warning" if face.confidence >= 40
                else "danger",
            ),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_metric_card(
                "Distance Score",
                f"{face.distance:.4f}",
                "success" if face.match else "danger",
            ),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card("Model Used", face.model_used, "neutral"),
            unsafe_allow_html=True,
        )


# ── Helpers ─────────────────────────────────────────────────────────────
def _module_label(key: str) -> str:
    return {
        "ocr_extraction": "📝 OCR Confidence Risk",
        "document_validation": "✅ Validation Risk",
        "tampering_detection": "🔍 Tampering Risk",
        "face_verification": "👤 Face Verification Risk",
    }.get(key, key)


# ── Run ─────────────────────────────────────────────────────────────────
main()
