import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Ensure parent directory is in path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.visualization import (
    plot_budget_vs_revenue,
    plot_genre_revenue,
    plot_correlation_heatmap,
    plot_feature_importances
)

# Set page config
st.set_page_config(
    page_title="Visualization & Insights - Movie Box Office",
    page_icon="📈",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
    .section-header {
        color: #00cc96;
        font-weight: 700;
        margin-bottom: 20px;
        border-bottom: 2px solid #eaeaea;
        padding-bottom: 10px;
    }
    .metric-card {
        background-color: #1e293b;
        color: #f8fafc !important;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.15);
        border-left: 4px solid #00cc96;
        text-align: left;
    }
    .metric-card p {
        color: #cbd5e1 !important;
    }
    .metric-label {
        font-size: 14px;
        color: #94a3b8 !important;
        margin-bottom: 5px;
    }
    .metric-val {
        font-size: 22px;
        font-weight: 800;
        color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2 style="color: #00cc96; margin-bottom: 0;">🎬 Movie Box Office</h2>
        <small style="color: gray;">AI Predictive Analytics</small>
    </div>
""", unsafe_allow_html=True)

st.title("📈 Module 3: Visualization & Insights")
st.write("Explore trends, correlations, genre performances, and model feature importances through interactive Plotly figures.")

if st.session_state["dataset"] is None:
    st.warning("⚠️ No dataset loaded. Please go to the 'Metadata Collection' page first and load the data.")
else:
    df = st.session_state["dataset"]

    # Dashboard sidebar filters
    st.sidebar.subheader("📊 Dashboard Filters")
    
    # 1. Genre filter
    available_genres = sorted(df["Genre"].unique().tolist())
    selected_genres = st.sidebar.multiselect(
        "Select Genres:",
        options=available_genres,
        default=available_genres
    )
    
    # 2. Release Year filter
    min_year = int(df["Release_Year"].min())
    max_year = int(df["Release_Year"].max())
    selected_years = st.sidebar.slider(
        "Select Release Years:",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )
    
    # Apply filters to working dataset
    filtered_df = df[
        (df["Genre"].isin(selected_genres)) &
        (df["Release_Year"] >= selected_years[0]) &
        (df["Release_Year"] <= selected_years[1])
    ]
    
    if filtered_df.empty:
        st.error("No movies match the selected filters. Please adjust your selections in the sidebar.")
    else:
        # Dashboard Summary Metrics
        st.markdown('<h3 class="section-header">1. Dashboard Overview</h3>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        # Calculate summary numbers
        highest_revenue_movie = filtered_df.loc[filtered_df["Revenue"].idxmax()]
        avg_budget = filtered_df["Budget"].mean()
        avg_revenue = filtered_df["Revenue"].mean()
        
        # Approximate ROI: (Revenue - Budget) / Budget
        # Grouped average ROI
        roi = ((filtered_df["Revenue"] - filtered_df["Budget"]) / filtered_df["Budget"]).mean() * 100
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-label">Highest Revenue Movie</p>
                    <p class="metric-val" style="font-size: 16px; height: 24px; text-overflow: ellipsis; overflow: hidden; white-space: nowrap;">
                        {highest_revenue_movie['Title']}
                    </p>
                    <p style="margin: 0; color: #00cc96; font-weight: 700;">${highest_revenue_movie['Revenue']:,.0f}</p>
                </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
                <div class="metric-card" style="border-left-color: #636EFA;">
                    <p class="metric-label">Average Budget</p>
                    <p class="metric-val" style="height: 24px;"></p>
                    <p style="margin: 0; color: #636EFA; font-weight: 700;">${avg_budget:,.0f}</p>
                </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
                <div class="metric-card" style="border-left-color: #ef553b;">
                    <p class="metric-label">Average Revenue</p>
                    <p class="metric-val" style="height: 24px;"></p>
                    <p style="margin: 0; color: #ef553b; font-weight: 700;">${avg_revenue:,.0f}</p>
                </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
                <div class="metric-card" style="border-left-color: #ffb74d;">
                    <p class="metric-label">Avg Return on Investment (ROI)</p>
                    <p class="metric-val" style="height: 24px;"></p>
                    <p style="margin: 0; color: #ffb74d; font-weight: 700;">{roi:.1f}%</p>
                </div>
            """, unsafe_allow_html=True)

        st.write("---")

        # Visualization plots
        st.markdown('<h3 class="section-header">2. Revenue Trends & Distributions</h3>', unsafe_allow_html=True)
        
        tab_scatter, tab_genre = st.tabs(["Budget vs Revenue Analysis", "Genre Performance Breakdown"])
        
        with tab_scatter:
            fig_scatter = plot_budget_vs_revenue(filtered_df)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with tab_genre:
            gcol1, gcol2 = st.columns([1, 4])
            with gcol1:
                genre_plot_type = st.radio("Plot Type:", ("Bar", "Box"))
            with gcol2:
                fig_genre = plot_genre_revenue(filtered_df, genre_plot_type)
                st.plotly_chart(fig_genre, use_container_width=True)

        st.write("---")
        
        st.markdown('<h3 class="section-header">3. Correlations & Feature Importances</h3>', unsafe_allow_html=True)
        
        col_heat, col_feat = st.columns(2)
        
        with col_heat:
            st.write("##### Feature Correlation Heatmap")
            fig_heat = plot_correlation_heatmap(filtered_df)
            st.plotly_chart(fig_heat, use_container_width=True)
            
        with col_feat:
            st.write("##### Model Feature Importance")
            if st.session_state["model_package"] is None:
                st.info("ℹ️ Train a model in 'Predictive Modeling' to unlock feature importance rankings.")
            else:
                package = st.session_state["model_package"]
                fig_feat = plot_feature_importances(package["importances"], package["features"])
                st.plotly_chart(fig_feat, use_container_width=True)
