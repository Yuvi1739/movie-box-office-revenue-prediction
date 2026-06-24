import streamlit as st
import pandas as pd
import os
import sys

# Ensure parent directory is in path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.preprocessing import remove_duplicates, impute_missing_values, get_dataset_stats

# Set page config
st.set_page_config(
    page_title="Metadata Collection - Movie Box Office",
    page_icon="📊",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
    .section-header {
        color: #636EFA;
        font-weight: 700;
        margin-bottom: 20px;
        border-bottom: 2px solid #eaeaea;
        padding-bottom: 10px;
    }
    .stats-card {
        background-color: #1e293b;
        color: #f8fafc !important;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #334155;
        text-align: center;
    }
    .stats-card p {
        color: #cbd5e1 !important;
        margin: 0;
    }
    .stats-num {
        font-size: 24px;
        font-weight: 800;
        color: #ef553b !important;
        margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2 style="color: #636EFA; margin-bottom: 0;">🎬 Movie Box Office</h2>
        <small style="color: gray;">AI Predictive Analytics</small>
    </div>
""", unsafe_allow_html=True)

st.title("📊 Module 1: Movie Metadata Collection")
st.write("Upload a CSV dataset or load the sample movie dataset to preview, clean, and analyze its metadata structures.")

st.markdown('<h3 class="section-header">1. Load Dataset</h3>', unsafe_allow_html=True)

# Data source selection
data_source = st.radio("Choose Dataset Source:", ("Load Sample Movie Dataset", "Upload Custom CSV File"))

df_raw = None

if data_source == "Load Sample Movie Dataset":
    sample_path = os.path.join("datasets", "movie_dataset.csv")
    if os.path.exists(sample_path):
        try:
            df_raw = pd.read_csv(sample_path)
            st.success("✅ Sample movie dataset loaded successfully!")
        except Exception as e:
            st.error(f"Error loading sample dataset: {e}")
    else:
        st.error(f"Sample dataset file not found at '{sample_path}'. Please verify.")
else:
    uploaded_file = st.file_uploader("Upload your movie dataset (CSV format):", type=["csv"])
    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success("✅ Custom CSV dataset uploaded successfully!")
        except Exception as e:
            st.error(f"Error reading uploaded CSV file: {e}")

if df_raw is not None:
    # Save raw dataset to state if not already set
    if st.session_state["dataset_raw"] is None or not st.session_state["dataset_raw"].equals(df_raw):
        st.session_state["dataset_raw"] = df_raw.copy()
        st.session_state["dataset"] = df_raw.copy()  # Initially, processed matches raw

    df_working = st.session_state["dataset"].copy()

    # Data Preview
    st.markdown('<h3 class="section-header">2. Data Preview</h3>', unsafe_allow_html=True)
    
    st.write("##### Quick Peek (First 5 Rows)")
    st.dataframe(df_working.head(5), use_container_width=True)
    
    # Dataset statistics columns
    stats = get_dataset_stats(df_working)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="stats-card"><p>Total Records</p><p class="stats-num">{stats["num_rows"]}</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stats-card"><p>Total Columns</p><p class="stats-num">{stats["num_cols"]}</p></div>', unsafe_allow_html=True)
    with col3:
        total_missing = sum(stats["missing_values"].values())
        st.markdown(f'<div class="stats-card"><p>Total Missing Values</p><p class="stats-num">{total_missing}</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="stats-card"><p>Duplicate Rows</p><p class="stats-num">{stats["duplicates"]}</p></div>', unsafe_allow_html=True)

    st.write("---")

    # Data Cleaning operations
    st.markdown('<h3 class="section-header">3. Data Preprocessing & Cleaning</h3>', unsafe_allow_html=True)
    
    clean_col1, clean_col2 = st.columns(2)
    
    with clean_col1:
        st.write("##### Handle Missing Values")
        null_columns = [col for col, val in stats["missing_values"].items() if val > 0]
        
        if len(null_columns) == 0:
            st.info("🎉 No missing values detected in the dataset!")
        else:
            selected_null_col = st.selectbox("Select Column with Missing Values:", null_columns)
            imputation_strategy = st.selectbox("Select Imputation Strategy:", ("Mean", "Median", "Mode", "Drop Rows"))
            
            if st.button("Apply Imputation", key="apply_impute"):
                try:
                    st.session_state["dataset"] = impute_missing_values(st.session_state["dataset"], selected_null_col, imputation_strategy)
                    st.success(f"Successfully applied {imputation_strategy} imputation to column '{selected_null_col}'!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Imputation error: {e}")
                    
    with clean_col2:
        st.write("##### Remove Duplicates")
        if stats["duplicates"] == 0:
            st.info("🎉 No duplicate rows detected in the dataset!")
        else:
            st.warning(f"Detected {stats['duplicates']} duplicate rows.")
            if st.button("Drop Duplicate Rows", key="drop_dupes"):
                try:
                    cleaned_df, count = remove_duplicates(st.session_state["dataset"])
                    st.session_state["dataset"] = cleaned_df
                    st.success(f"Successfully removed {count} duplicate rows!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error dropping duplicates: {e}")

    st.write("---")
    
    # Dataset statistics section
    st.markdown('<h3 class="section-header">4. Dataset Statistics</h3>', unsafe_allow_html=True)
    
    tabs1, tabs2 = st.tabs(["Numerical Summary", "Column Details & Data Types"])
    
    with tabs1:
        st.write("##### Descriptive Statistics for Numerical Columns")
        st.dataframe(df_working.describe(), use_container_width=True)
        
    with tabs2:
        st.write("##### Structural Information")
        info_df = pd.DataFrame(stats["columns_info"])
        st.dataframe(info_df, use_container_width=True)

    # Revert all changes button
    if st.button("Reset Dataset to Raw / Revert Cleaning"):
        st.session_state["dataset"] = st.session_state["dataset_raw"].copy()
        st.success("Reverted all cleaning operations. Dataset reset to raw state.")
        st.rerun()
else:
    st.info("Please load or upload a movie dataset to begin metadata collection.")
