import streamlit as st

from modules.dashboard import show_dashboard
from modules.prediction import show_prediction
from modules.performance import show_performance


# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="RNN Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)


# ==========================
# Custom Styling
# ==========================

st.markdown("""
<style>

.main-title {
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#ff4b4b;
}

.subtitle {
    text-align:center;
    color:gray;
    font-size:18px;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)


# ==========================
# Header
# ==========================

st.markdown(
    """
    <h1 class="main-title">
    🎬 AI Movie Sentiment Analysis System
    </h1>

    <p class="subtitle">
    Deep Learning based Movie Review Classification using RNN
    </p>
    """,
    unsafe_allow_html=True
)


st.markdown("---")


# ==========================
# Navigation Menu
# ==========================

page = st.radio(
    "Navigate",
    [
        "🏠 Dashboard",
        "🎯 Prediction",
        "📈 Model Performance"
    ],
    horizontal=True
)


st.markdown("---")


# ==========================
# Page Routing
# ==========================

if page == "🏠 Dashboard":

    show_dashboard()


elif page == "🎯 Prediction":

    show_prediction()


elif page == "📈 Model Performance":

    show_performance()