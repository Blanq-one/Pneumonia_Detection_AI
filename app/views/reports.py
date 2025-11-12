"""
Utilities for rendering training/evaluation reports.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st


def render_reports(report_dir: Path = Path("reports")) -> None:
    """
    Render stored evaluation artifacts in Streamlit.
    """
    st.header("Evaluation Reports")
    if not report_dir.exists():
        st.info("No reports generated yet. Train the model first.")
        return

    for artifact in ["confusion_matrix.png", "roc_curve.png", "pr_curve.png"]:
        path = report_dir / artifact
        if path.exists():
            st.image(str(path), caption=artifact.replace("_", " ").title())
        else:
            st.warning(f"{artifact} not found.")

