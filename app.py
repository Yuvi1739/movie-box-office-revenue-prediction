import streamlit as st
import pandas as pd
import os

# Set page config
st.set_page_config(
    page_title="Movie Box Office Prediction",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
    .stButton>button {
        background-color: #636EFA;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #434ebc;
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(50,50,93,.11), 0 1px 3px rgba(0,0,0,.08);
    }
    .feature-card {
        background-color: #1e293b;
        color: #f8fafc !important;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.15);
        margin-bottom: 20px;
        border-left: 5px solid #636EFA;
        transition: all 0.3s ease;
    }
    .feature-card h3 {
        color: #ffffff !important;
        margin-top: 0;
    }
    .feature-card p {
        color: #cbd5e1 !important;
        line-height: 1.6;
    }
    .feature-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.25);
    }
    .header-style {
        background: linear-gradient(135deg, #636EFA, #EF553B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Session State
if "dataset" not in st.session_state:
    st.session_state["dataset"] = None
if "dataset_raw" not in st.session_state:
    st.session_state["dataset_raw"] = None
if "model_package" not in st.session_state:
    st.session_state["model_package"] = None
if "encoders" not in st.session_state:
    st.session_state["encoders"] = None

# Sidebar branding
st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2 style="color: #636EFA; margin-bottom: 0;">🎬 Movie Box Office</h2>
        <small style="color: gray;">AI Predictive Analytics</small>
    </div>
""", unsafe_allow_html=True)
st.sidebar.info("Use the sidebar navigation to move between modules. Start with Metadata Collection to load data.")

# Main page layout
st.markdown('<h1 class="header-style">Movie Box Office Revenue Prediction</h1>', unsafe_allow_html=True)
st.write("An end-to-end Machine Learning web application designed to collect movie metadata, preprocess datasets, train Random Forest predictive models, and provide interactive visualizations and box office revenue insights.")

st.markdown("---")

# Feature highlights columns
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
        <div class="feature-card">
            <h3>📊 1. Metadata Collection</h3>
            <p>Upload your own CSV or use the sample movie dataset. Inspect shape, columns, missing values, and handle cleaning operations (imputation & deduplication) in real-time.</p>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class="feature-card" style="border-left-color: #EF553B;">
            <h3>🤖 2. Predictive Modeling</h3>
            <p>Select features, train a <b>Random Forest Regressor</b> model with custom hyperparameters, evaluate performance (R², MAE, RMSE), and use the model to predict box office revenues via an interactive form.</p>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div class="feature-card" style="border-left-color: #00CC96;">
            <h3>📈 3. Visualization & Insights</h3>
            <p>Explore gorgeous Plotly dashboards showing Budget vs Revenue trends, genre distributions, Gini feature importance plots, and correlation heatmaps.</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Current Status Section
st.subheader("💡 Application Status Summary")
scol1, scol2, scol3 = st.columns(3)

with scol1:
    if st.session_state["dataset"] is not None:
        st.success(f"✅ Data Loaded ({len(st.session_state['dataset'])} movies)")
    else:
        st.warning("⚠️ No data loaded yet. Go to 'Metadata Collection' to load a dataset.")

with scol2:
    if st.session_state["model_package"] is not None:
        st.success("✅ ML Model Trained & Loaded")
    else:
        st.warning("⚠️ No model trained yet. Go to 'Predictive Modeling' to train a model.")

with scol3:
    if st.session_state["dataset"] is not None:
        st.info("✅ Visualization Dashboards Ready")
    else:
        st.warning("⚠️ Load data first to view visualizations.")

# Quick Start Guide
st.markdown("### 🚀 Quick Start Guide")
st.markdown("""
1. Navigate to **Metadata Collection** in the left sidebar.
2. Click **Load Sample Movie Dataset** (or upload your custom movie CSV file).
3. Verify the statistics and click **Apply Preprocessing** to clean and prepare the dataset.
4. Navigate to **Predictive Modeling** to train a Random Forest model on the cleaned data.
5. Provide hypothetical movie inputs in the **Prediction Form** to estimate its box office revenue.
6. Check **Visualization & Insights** to analyze correlations and trends!
""")
