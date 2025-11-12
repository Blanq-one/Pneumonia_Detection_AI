"""
Streamlit UI for interactive inference.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Tuple
import base64
import time

import streamlit as st
from PIL import Image

from app.controllers import InferenceController
from app.utils.logger import get_logger

LOGGER = get_logger(__name__)


PALETTE = {
    "background": "#0F1419",
    "background_gradient": "linear-gradient(135deg, rgba(15, 20, 25, 0.95) 0%, rgba(20, 26, 32, 0.95) 45%, rgba(12, 28, 54, 0.92) 100%)",
    "card": "rgba(255,255,255,0.05)",
    "card_dark": "rgba(10,16,24,0.75)",
    "primary": "#0066FF",
    "primary_glow": "0 0 25px rgba(0,102,255,0.45)",
    "success": "#00D084",
    "alert": "#FF6B5B",
    "text": "#E8EAED",
    "text_muted": "rgba(232,234,237,0.65)",
}


@st.cache_resource
def get_controller() -> InferenceController:
    return InferenceController()


def apply_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {PALETTE["background_gradient"]};
            font-family: 'Inter', sans-serif;
            color: {PALETTE["text"]};
        }}
        .main {{
            padding-top: 0 !important;
        }}
        .app-header {{
            position: relative;
            z-index: 2;
            padding: 2rem 2.6rem;
            border-radius: 28px;
            background: {PALETTE["card_dark"]};
            box-shadow: {PALETTE["primary_glow"]};
            backdrop-filter: blur(28px);
            margin-bottom: 2rem;
            border: 1px solid rgba(255,255,255,0.08);
        }}
        .header-title {{
            font-size: 2.4rem;
            font-weight: 700;
            color: {PALETTE["primary"]};
            margin: 0;
        }}
        .header-subtitle {{
            font-size: 1rem;
            color: {PALETTE["text_muted"]};
            opacity: 0.9;
            margin-top: 0.4rem;
        }}
        .glass-card {{
            background: {PALETTE["card"]};
            border-radius: 26px;
            padding: 2rem;
            box-shadow: 0 28px 85px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(26px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 2rem;
        }}
        .upload-area {{
            border: 2px dashed rgba(255, 255, 255, 0.14);
            border-radius: 22px;
            padding: 2.6rem;
            text-align: center;
            transition: border 0.3s ease;
            color: {PALETTE["text"]};
            background: rgba(255,255,255,0.04);
        }}
        .upload-area:hover {{
            border-color: {PALETTE["primary"]};
            box-shadow: 0 0 25px rgba(0,102,255,0.28);
        }}
        .confidence-wrapper {{
            position: relative;
            z-index: 2;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 1rem 0;
        }}
        .confidence-ring {{
            --progress: 0deg;
            --accent: {PALETTE["alert"]};
            width: 220px;
            height: 220px;
            border-radius: 50%;
            background: conic-gradient(var(--accent) var(--progress), rgba(255,255,255,0.08) var(--progress));
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: inset 0 0 35px rgba(0,0,0,0.28), 0 0 45px rgba(255,107,91,0.35);
            position: relative;
            overflow: hidden;
        }}
        .confidence-ring::after {{
            content: "";
            position: absolute;
            width: 156px;
            height: 156px;
            border-radius: 50%;
            background: rgba(15, 20, 25, 0.85);
            border: 1px solid rgba(255,255,255,0.12);
            backdrop-filter: blur(12px);
        }}
        .confidence-value {{
            position: absolute;
            font-size: 3.4rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: {PALETTE["text"]};
            text-shadow: 0 0 35px rgba(255,107,91,0.45);
            z-index: 2;
        }}
        .status-pill {{
            position: relative;
            z-index: 2;
            display: inline-flex;
            align-items: center;
            gap: 0.8rem;
            padding: 0.45rem 1.2rem;
            border-radius: 999px;
            font-weight: 600;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.25);
            margin-bottom: 1rem;
            letter-spacing: 0.08em;
        }}
        .action-buttons {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
        }}
        .stButton>button {{
            background: linear-gradient(135deg, {PALETTE["primary"]}, #1A87FF);
            color: white;
            border: none;
            border-radius: 16px;
            padding: 0.85rem 1.6rem;
            font-weight: 600;
            box-shadow: 0 18px 45px rgba(0, 102, 255, 0.35);
            letter-spacing: 0.05em;
        }}
        .stDownloadButton>button {{
            border-radius: 16px;
            font-weight: 600;
            padding: 0.85rem 1.6rem;
            background: rgba(255,255,255,0.10);
            color: {PALETTE["text"]};
            border: 1px solid rgba(255,255,255,0.18);
        }}
        .disclaimer {{
            font-size: 0.9rem;
            line-height: 1.6;
            color: {PALETTE["text_muted"]};
        }}
        .history-badge {{
            display: inline-block;
            padding: 0.45rem 1rem;
            background: rgba(255,255,255,0.08);
            border-radius: 12px;
            margin-right: 0.8rem;
            font-size: 0.9rem;
            color: {PALETTE["text_muted"]};
        }}
        .metric-card {{
            background: rgba(255,255,255,0.05);
            border-radius: 20px;
            padding: 1.4rem;
            border: 1px solid rgba(255,255,255,0.08);
        }}
        div[data-testid="stVerticalBlock"] > div:has(> div.metric-card) {{
            padding: 0 !important;
        }}
        .legend-dot {{
            display:inline-flex;
            width:12px;
            height:12px;
            border-radius:999px;
        }}
        .toggle-pill {{
            border-radius: 999px !important;
            border: 1px solid rgba(255,255,255,0.18) !important;
            background: rgba(255,255,255,0.08) !important;
        }}
        .prob-card {{
            background: rgba(255,255,255,0.04);
            border-radius: 18px;
            padding: 1rem 1.4rem;
            border: 1px solid rgba(255,255,255,0.08);
            display: flex;
            align-items: center;
            gap: 1rem;
            justify-content: space-between;
        }}
        .prob-label {{
            font-size: 0.95rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: rgba(232,234,237,0.75);
        }}
        .prob-bar {{
            position: relative;
            flex: 1;
            height: 10px;
            background: rgba(255,255,255,0.08);
            border-radius: 999px;
            overflow: hidden;
        }}
        .prob-fill {{
            position: absolute;
            top: 0;
            bottom: 0;
            left: 0;
            border-radius: 999px;
        }}
        .prob-value {{
            font-size: 0.9rem;
            font-weight: 600;
            color: rgba(255,255,255,0.75);
            min-width: 64px;
            text-align: right;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="app-header">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap;">
                <div>
                    <p class="header-title">Pneumonia Detection AI</p>
                    <p class="header-subtitle">
                        Chest X-ray triage assistant with explainable Grad-CAM overlays.
                    </p>
                </div>
                <div style="display:flex; align-items:center; gap:1rem; margin-top:0.8rem;">
                    <div style="text-align:right;">
                        <span class="history-badge">Clinic: Krish's Clinic</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confidence_gauge(confidence: float, accent: str) -> None:
    percentage = confidence * 100
    clamped = max(0.0, min(100.0, percentage))
    degrees = clamped * 3.6
    st.markdown(
        f"""
        <div class="confidence-wrapper">
            <div class="confidence-ring" style="--progress:{degrees}deg; --accent:{accent};">
                <span class="confidence-value">{percentage:.1f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_status_badge(label: str) -> Tuple[str, str]:
    if label.lower() == "pneumonia":
        return "Pneumonia Detected", PALETTE["alert"]
    return "Normal", PALETTE["success"]


def render_probability_card(label: str, value: float, color: str) -> None:
    percentage = max(0.0, min(100.0, value * 100))
    st.markdown(
        f"""
        <div class="prob-card">
            <span class="prob-label">{label}</span>
            <div class="prob-bar">
                <div class="prob-fill" style="width:{percentage}%; background:{color};"></div>
            </div>
            <span class="prob-value">{percentage:.1f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_actions(report_text: str, explanation_path: Path) -> None:
    cols = st.columns([1, 1, 1])
    with cols[0]:
        st.download_button(
            "Download Report",
            data=report_text.encode("utf-8"),
            file_name="pneumonia_detection_report.txt",
            mime="text/plain",
        )
    with cols[1]:
        st.markdown(
            """
            <a href="javascript:window.print()" style="
               display:inline-block;
               padding:0.65rem 1.4rem;
               border-radius:14px;
               background:rgba(255,255,255,0.18);
               border:1px solid rgba(255,255,255,0.38);
               font-weight:600;
               color:inherit;
               text-decoration:none;
            ">Print Summary</a>
            """,
            unsafe_allow_html=True,
        )
    with cols[2]:
        if explanation_path.exists():
            with explanation_path.open("rb") as f:
                st.download_button(
                    "Download Grad-CAM",
                    data=f.read(),
                    file_name="pneumonia_gradcam.png",
                    mime="image/png",
                )
        else:
            st.button("Share Results", disabled=True)


def render_disclaimer() -> None:
    st.markdown(
        """
        <div class="glass-card">
            <h4 style="margin-top:0;">Clinical Disclaimer</h4>
            <p class="disclaimer">
                This AI assistant provides supportive analysis for licensed clinicians. Results should be interpreted
                alongside clinical findings, patient history, and radiologist reports. Not cleared for direct diagnostic
                decision-making without human oversight.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Pneumonia Detection AI",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    apply_custom_css()
    render_header()

    with st.sidebar:
        st.subheader("Patient Snapshot")
        st.text_input("Patient Name", placeholder="e.g., Jane Doe")
        st.text_input("Medical Record #", placeholder="e.g., MRN-102938")
        st.text_input("Ordering Physician", placeholder="e.g., Dr. S. Carter")
        st.date_input("Study Date")
        st.divider()
        st.subheader("Past Exams")
        st.write("No prior imaging within the last 12 months.")

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### Upload Chest X-ray")
    st.markdown(
        """
        <div class="upload-area">
            Drag & drop your DICOM export or select an image file (PNG, JPG).
        </div>
        """,
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader("", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin-top:0;">Workflow</h4>
                <ol>
                    <li>Upload an anterior-posterior chest X-ray.</li>
                    <li>Model analyzes lung fields and generates Grad-CAM overlays.</li>
                    <li>Review AI triage result, confidence, and explanations.</li>
                    <li>Download or print a screening report for the patient record.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_disclaimer()
        return

    file_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(file_bytes)).convert("RGB")
    controller = get_controller()
    with st.spinner("Analyzing image with Pneumonia Detection AI..."):
        start = time.perf_counter()
        result = controller.predict_from_pil(image)
        elapsed = time.perf_counter() - start

    label = result["label"]
    confidence = result["confidence"]
    probabilities = result.get("probabilities", {})
    explanation_path = Path(result["explanation_path"])
    explanation_b64 = result.get("explanation_base64")
    heatmap_image = None
    if explanation_b64:
        try:
            heatmap_image = Image.open(BytesIO(base64.b64decode(explanation_b64))).convert("RGB")
        except Exception:  # pragma: no cover - fallback if base64 fails
            heatmap_image = None
    if heatmap_image is None and explanation_path.exists():
        heatmap_image = Image.open(explanation_path)

    status_text, accent_color = build_status_badge(label)
    normal_prob = probabilities.get("Normal", 0.0)
    pneumonia_prob = probabilities.get("Pneumonia", 0.0)
    dimensions = f"{image.width} × {image.height}"
    file_size_mb = len(file_bytes) / (1024 * 1024)

    left_col, right_col = st.columns((1.55, 1), gap="large")

    with left_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Upload Study")
        st.markdown(
            "<p style='color:rgba(232,234,237,0.65);'>Drag and drop chest X-ray (PNG, JPG). "
            "Ensure PHI is removed prior to upload.</p>",
            unsafe_allow_html=True,
        )
        st.image(image, caption="Uploaded AP/PA View", use_column_width=True, output_format="JPEG")
        meta_cols = st.columns(2)
        with meta_cols[0]:
            st.markdown("###### Study Metadata")
            st.markdown(
                f"""
                - Dimensions: `{dimensions}`  
                - File size: `{file_size_mb:.2f} MB`  
                - Acquisition: Horizon Care Center  
                """,
            )
        with meta_cols[1]:
            st.markdown("###### Recommendations")
            st.markdown(
                """
                - Compare with prior imaging  
                - Correlate with lab results  
                - Escalate to radiologist review  
                """
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Workflow Overview")
        st.markdown(
            """
            1. Upload chest radiograph (AP/PA).  
            2. AI highlights suspicious opacities via Grad-CAM.  
            3. Review probabilities and confidence.  
            4. Export report for clinician verification.  
            """,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="status-pill" style="border-color:{accent_color}; color:{accent_color}; background:rgba(255,255,255,0.08); box-shadow:0 0 25px {accent_color}1A;">{status_text}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### AI Analysis")
        render_confidence_gauge(confidence, accent_color)
        st.markdown(
            f"<p style='text-align:center; font-size:1rem; color:{PALETTE['text_muted']}; margin-top:-0.5rem;'>"
            f"Prediction confidence: <strong>{confidence*100:.2f}%</strong></p>",
            unsafe_allow_html=True,
        )

        metric_cols = st.columns(2)
        with metric_cols[0]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <p style="font-size:0.75rem; letter-spacing:0.14em; text-transform:uppercase; color:{PALETTE['text_muted']}; margin-bottom:0.3rem;">Processing Time</p>
                    <p style="font-size:1.1rem; font-weight:600;">{elapsed:.2f} s</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_cols[1]:
            st.markdown(
                """
                <div class="metric-card">
                    <p style="font-size:0.75rem; letter-spacing:0.14em; text-transform:uppercase; color:rgba(232,234,237,0.65); margin-bottom:0.3rem;">Model Version</p>
                    <p style="font-size:1.1rem; font-weight:600;">ResNet34 · v1.0.0</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Probability Breakdown")
        render_probability_card("Pneumonia", pneumonia_prob, "rgba(255,107,91,0.85)")
        render_probability_card("Normal", normal_prob, "rgba(0,208,132,0.85)")

        report_summary = (
            "Pneumonia Detection AI Report\n"
            f"Prediction: {label}\n"
            f"Confidence: {confidence*100:.2f}%\n"
            f"Pneumonia probability: {pneumonia_prob*100:.2f}%\n"
            f"Normal probability: {normal_prob*100:.2f}%\n"
            "Recommendation: Review alongside radiologist findings.\n"
        )
        render_actions(report_summary, explanation_path)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Grad-CAM Comparison")
        if heatmap_image:
            cam_cols = st.columns(2, gap="large")
            with cam_cols[0]:
                st.image(
                    image,
                    caption="Original X-ray",
                    use_column_width=True,
                    output_format="JPEG",
                )
            with cam_cols[1]:
                st.image(
                    heatmap_image,
                    caption="Grad-CAM Overlay",
                    use_column_width=True,
                    output_format="PNG",
                )
        else:
            st.warning("Grad-CAM explanation not available.")
        st.markdown(
            """
            <div style="display:flex; gap:14px; margin-top:0.6rem; font-size:0.78rem; color:rgba(232,234,237,0.65);">
                <span><span class="legend-dot" style="background:#FF6B5B;"></span>&nbsp;High activation</span>
                <span><span class="legend-dot" style="background:#FACC15;"></span>&nbsp;Moderate</span>
                <span><span class="legend-dot" style="background:#3B82F6;"></span>&nbsp;Low</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Clinical Notes")
        st.markdown(
            """
            - AI output is advisory; correlate with radiographic interpretation.  
            - Consider lab markers (CRP, WBC) and patient vitals.  
            - Document clinical follow-up and notify attending physician if pneumonia is suspected.  
            """,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Patient History & Notes", expanded=False):
        st.markdown(
            """
            - Symptoms reported: _e.g., cough, fever (optional)_  
            - Previous imaging: _No prior pneumonia findings_  
            - Radiologist notes: _Pending review_
            """,
            unsafe_allow_html=True,
        )

    render_disclaimer()


if __name__ == "__main__":
    main()
