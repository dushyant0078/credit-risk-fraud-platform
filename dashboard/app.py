"""Streamlit dashboard for the credit risk and fraud detection platform.

Page routing is wired up here in Milestone 2. Each page currently
renders a placeholder — they get filled in as the underlying
pipeline stages land (EDA in Milestone 4, explainability in
Milestone 8, business analytics in Milestone 10).
"""

from __future__ import annotations

import streamlit as st

PAGES = (
    "Dashboard",
    "Upload CSV",
    "Fraud Detection",
    "Credit Risk Prediction",
    "Explainability",
    "Model Metrics",
    "Business Analytics",
)


def render_placeholder(page: str) -> None:
    st.title(page)
    st.info(f"'{page}' will be implemented as its dependent milestone lands.")


def main() -> None:
    st.set_page_config(
        page_title="Credit Risk & Fraud Detection Platform",
        layout="wide",
    )
    page = st.sidebar.radio("Navigate", PAGES)
    render_placeholder(page)


if __name__ == "__main__":
    main()
