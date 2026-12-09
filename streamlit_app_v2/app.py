from __future__ import annotations

import streamlit as st

from streamlit_app_v2.pages.prediction import render as render_prediction


st.set_page_config(
    page_title="Démo de prédiction | Radiographies COVID-19",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --xray-ink: #17312f;
        --xray-muted: #61716e;
        --xray-accent: #0f766e;
        --xray-coral: #d35f43;
        --xray-line: #dce7e3;
    }
    .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { border-right: 1px solid var(--xray-line); }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--xray-line);
        border-radius: 8px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] { color: var(--xray-muted); }
    h1, h2, h3 { color: var(--xray-ink); }
    .xray-kicker { color: var(--xray-accent); font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.navigation(
    [st.Page(render_prediction, title="Démo de prédiction", url_path="prediction", default=True)],
    position="hidden",
).run()