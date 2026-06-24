"""
Visualization utilities for the Movie Box Office Revenue Prediction project.
Generates beautiful and interactive Plotly figures.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import logging

logger = logging.getLogger(__name__)

# Premium color palette definitions
PRIMARY_COLOR = "#636EFA"  # Vibrant blue/purple
SECONDARY_COLOR = "#EF553B"  # Coral
ACCENT_COLOR = "#00CC96"  # Mint green
TEMPLATE = "plotly_white"

def plot_budget_vs_revenue(df: pd.DataFrame) -> go.Figure:
    """
    Creates a scatter plot showing Budget vs Revenue, color-coded by Genre.
    """
    try:
        fig = px.scatter(
            df,
            x="Budget",
            y="Revenue",
            color="Genre",
            hover_name="Title",
            hover_data=["Popularity", "Vote_Average", "Release_Year"],
            title="Movie Budget vs. Box Office Revenue",
            labels={"Budget": "Budget ($)", "Revenue": "Revenue ($)"},
            template=TEMPLATE,
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        # Update layout
        fig.update_layout(
            title_font_size=20,
            xaxis_title="Budget ($)",
            yaxis_title="Revenue ($)",
            legend_title="Genre",
            hovermode="closest",
            margin=dict(l=40, r=40, t=60, b=40)
        )
        # Add diagonal line (y=x) representing break-even point
        max_val = max(df["Budget"].max(), df["Revenue"].max())
        fig.add_shape(
            type="line",
            x0=0, y0=0, x1=max_val, y1=max_val,
            line=dict(color="grey", width=1.5, dash="dash"),
            name="Break-even"
        )
        return fig
    except Exception as e:
        logger.error(f"Error creating budget vs revenue plot: {e}")
        raise e

def plot_genre_revenue(df: pd.DataFrame, plot_type: str = "Bar") -> go.Figure:
    """
    Creates either a Bar plot showing mean revenue per genre or a Box plot showing the distribution.
    """
    try:
        if plot_type == "Bar":
            genre_stats = df.groupby("Genre")["Revenue"].mean().reset_index().sort_values(by="Revenue", ascending=False)
            fig = px.bar(
                genre_stats,
                x="Genre",
                y="Revenue",
                color="Genre",
                title="Average Box Office Revenue by Genre",
                labels={"Revenue": "Mean Revenue ($)"},
                template=TEMPLATE,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig.update_layout(showlegend=False)
        else:  # Box plot
            fig = px.box(
                df,
                x="Genre",
                y="Revenue",
                color="Genre",
                title="Revenue Distribution by Genre",
                labels={"Revenue": "Revenue ($)"},
                template=TEMPLATE,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig.update_layout(showlegend=False)
            
        fig.update_layout(
            title_font_size=20,
            xaxis_title="Genre",
            yaxis_title="Revenue ($)",
            margin=dict(l=40, r=40, t=60, b=40)
        )
        return fig
    except Exception as e:
        logger.error(f"Error creating genre revenue plot: {e}")
        raise e

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Computes and plots the correlation matrix of numerical features.
    """
    try:
        # Select numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale=px.colors.diverging.RdBu,
            zmin=-1,
            zmax=1,
            title="Numerical Features Correlation Matrix",
            template=TEMPLATE
        )
        fig.update_layout(
            title_font_size=20,
            margin=dict(l=40, r=40, t=60, b=40)
        )
        return fig
    except Exception as e:
        logger.error(f"Error creating correlation heatmap: {e}")
        raise e

def plot_feature_importances(importances: list[float], features: list[str]) -> go.Figure:
    """
    Plots the Gini importance values of features used by the Random Forest model.
    """
    try:
        imp_df = pd.DataFrame({
            "Feature": features,
            "Importance": importances
        }).sort_values(by="Importance", ascending=True)
        
        fig = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance",
            template=TEMPLATE,
            color="Importance",
            color_continuous_scale=px.colors.sequential.Viridis
        )
        fig.update_layout(
            title_font_size=20,
            xaxis_title="Relative Importance Score",
            yaxis_title="Feature",
            coloraxis_showscale=False,
            margin=dict(l=40, r=40, t=60, b=40)
        )
        return fig
    except Exception as e:
        logger.error(f"Error creating feature importance plot: {e}")
        raise e
