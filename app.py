"""Run with streamlit run app.py, or open IsingLab.html directly."""

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="IsingLab · 图与自旋实验室", layout="wide", initial_sidebar_state="collapsed"
)
page = Path(__file__).resolve().with_name("IsingLab.html")
st.html(
    '<style>[data-testid="stMainBlockContainer"]{padding:.5rem;max-width:1600px}'
    '[data-testid="stHeader"]{display:none}</style>'
)
st.iframe(page, height=880, alt="IsingLab · 伊辛实验室")
