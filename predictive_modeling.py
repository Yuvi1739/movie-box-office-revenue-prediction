import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Ensure parent directory is in path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.preprocessing import encode_categorical_columns
from utils.training import train_movie_model, save_model_package, predict_single

# Set page config
st.set_page_config(
    page_title="Predictive Modeling - Movie Box Office",
    page_icon="🤖",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
    .section-header {
        color: #ef553b;
        font-weight: 700;
        margin-bottom: 20px;
        border-bottom: 2px solid #eaeaea;
        padding-bottom: 10px;
    }
    .metric-box {
        background-color: #1e293b;
        color: #f8fafc !important;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.15);
        border-top: 4px solid #ef553b;
        text-align: center;
    }
    .metric-box p {
        color: #cbd5e1 !important;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 800;
        color: #ffffff !important;
    }
    .predict-box {
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #334155;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2 style="color: #ef553b; margin-bottom: 0;">🎬 Movie Box Office</h2>
        <small style="color: gray;">AI Predictive Analytics</small>
    </div>
""", unsafe_allow_html=True)

st.title("🤖 Module 2: Predictive Modeling")
st.write("Configure hyperparameters, split features, train a Random Forest model, evaluate its metrics, and perform single movie predictions.")

# Check if dataset is loaded
if st.session_state["dataset"] is None:
    st.warning("⚠️ No dataset loaded. Please go to the 'Metadata Collection' page first and load/clean the data.")
else:
    df_raw = st.session_state["dataset"]
    
    # Check for missing values before training
    total_nulls = df_raw.isnull().sum().sum()
    if total_nulls > 0:
        st.error(f"❌ The dataset contains {total_nulls} missing values. Please handle them first on the 'Metadata Collection' page.")
    else:
        st.markdown('<h3 class="section-header">1. Feature & Hyperparameter Configuration</h3>', unsafe_allow_html=True)
        
        # Setup columns for parameters
        param_col1, param_col2 = st.columns(2)
        
        # Identify default features and target
        numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_raw.select_dtypes(include=["object", "category"]).columns.tolist()
        
        # We want to exclude unique IDs or Titles from predictors
        title_candidates = [col for col in categorical_cols if "title" in col.lower() or "name" in col.lower()]
        
        default_target = "Revenue" if "Revenue" in df_raw.columns else numeric_cols[-1]
        default_features = [col for col in numeric_cols if col != default_target and col != "Release_Year"]
        
        # If Genre is categorical, we will label encode it
        default_categorical = [col for col in categorical_cols if col not in title_candidates]
        
        with param_col1:
            st.write("##### Feature Selection")
            target_var = st.selectbox("Select Target Variable (Y):", numeric_cols, index=numeric_cols.index(default_target))
            
            # Select predictors
            available_predictors = [col for col in df_raw.columns if col != target_var and col not in title_candidates]
            selected_features = st.multiselect(
                "Select Predictor Features (X):",
                options=available_predictors,
                default=[f for f in default_features + default_categorical if f in available_predictors]
            )
            
        with param_col2:
            st.write("##### Model Hyperparameters")
            n_estimators = st.slider("Number of Estimators (Trees):", min_value=10, max_value=500, value=100, step=10)
            
            max_depth_option = st.selectbox("Max Depth:", ("None (Unlimited)", "Custom Depth"))
            if max_depth_option == "Custom Depth":
                max_depth = st.slider("Select Max Depth:", min_value=1, max_value=50, value=10)
            else:
                max_depth = None
                
            min_samples_split = st.slider("Min Samples Split:", min_value=2, max_value=20, value=2)
            
            # Test split details
            test_size = st.slider("Test Set Split Ratio:", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
            random_state = st.number_input("Random Seed:", min_value=1, max_value=1000, value=42)

        st.write("---")
        
        # Train model section
        if st.button("🚀 Train Random Forest Regressor", use_container_width=True):
            if not selected_features:
                st.error("Please select at least one predictor feature.")
            else:
                with st.spinner("Preparing features and training model..."):
                    try:
                        # 1. Encode categorical columns in selected features
                        cat_to_encode = [col for col in selected_features if col in categorical_cols]
                        
                        df_encoded, encoders = encode_categorical_columns(df_raw, cat_to_encode)
                        
                        # 2. Fit RF Model
                        model, metrics, splits = train_movie_model(
                            df=df_encoded,
                            features=selected_features,
                            target=target_var,
                            test_size=test_size,
                            random_state=random_state,
                            n_estimators=n_estimators,
                            max_depth=max_depth,
                            min_samples_split=min_samples_split
                        )
                        
                        # Create package & store in session
                        model_package = {
                            "model": model,
                            "encoders": encoders,
                            "features": selected_features,
                            "target": target_var,
                            "metrics": metrics,
                            "importances": model.feature_importances_.tolist()
                        }
                        
                        st.session_state["model_package"] = model_package
                        
                        # Save to workspace path
                        save_path = os.path.join("models", "movie_rf_model.joblib")
                        save_model_package(model, encoders, selected_features, target_var, metrics, save_path)
                        
                        st.success(f"🎉 Model trained successfully and saved to '{save_path}'!")
                        
                    except Exception as e:
                        st.error(f"Training failed: {e}")

        # If model trained, display metrics and prediction form
        if st.session_state["model_package"] is not None:
            package = st.session_state["model_package"]
            metrics = package["metrics"]
            
            st.markdown('<h3 class="section-header">2. Model Evaluation Metrics</h3>', unsafe_allow_html=True)
            
            mcol1, mcol2, mcol3 = st.columns(3)
            with mcol1:
                st.markdown(f"""
                    <div class="metric-box">
                        <p style="margin-bottom: 5px;">R² Score (Goodness of Fit)</p>
                        <p class="metric-value">{metrics['R2']:.4f}</p>
                    </div>
                """, unsafe_allow_html=True)
            with mcol2:
                st.markdown(f"""
                    <div class="metric-box" style="border-top-color: #636EFA;">
                        <p style="margin-bottom: 5px;">Mean Absolute Error (MAE)</p>
                        <p class="metric-value">${metrics['MAE']:,.2f}</p>
                    </div>
                """, unsafe_allow_html=True)
            with mcol3:
                st.markdown(f"""
                    <div class="metric-box" style="border-top-color: #00CC96;">
                        <p style="margin-bottom: 5px;">Root Mean Squared Error (RMSE)</p>
                        <p class="metric-value">${metrics['RMSE']:,.2f}</p>
                    </div>
                """, unsafe_allow_html=True)

            st.write("---")

            # Prediction Form
            st.markdown('<h3 class="section-header">3. Box Office Revenue Predictor</h3>', unsafe_allow_html=True)
            st.write("Input parameters for a hypothetical movie and click 'Predict' to run inference using the trained Random Forest model.")
            
            with st.container():
                st.markdown('<div class="predict-box">', unsafe_allow_html=True)
                
                # Build input controls based on selected model features
                input_data = {}
                input_cols = st.columns(min(len(package["features"]), 3))
                
                for idx, feat in enumerate(package["features"]):
                    col_ctx = input_cols[idx % len(input_cols)]
                    with col_ctx:
                        if feat in package["encoders"]:
                            # Categorical column: present selector with original classes
                            classes = package["encoders"][feat].classes_.tolist()
                            input_data[feat] = st.selectbox(f"{feat}:", classes)
                        else:
                            # Numeric column
                            min_val = float(df_raw[feat].min())
                            max_val = float(df_raw[feat].max())
                            mean_val = float(df_raw[feat].mean())
                            
                            # Deduce step and type
                            if df_raw[feat].dtype in [np.int64, np.int32] or feat == "Release_Year":
                                input_data[feat] = st.number_input(
                                    f"{feat}:",
                                    min_value=int(min_val),
                                    max_value=int(max_val),
                                    value=int(mean_val),
                                    step=1
                                )
                            else:
                                input_data[feat] = st.number_input(
                                    f"{feat}:",
                                    min_value=min_val,
                                    max_value=max_val,
                                    value=mean_val,
                                    step=0.1
                                )
                
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🔮 Predict Revenue", use_container_width=True):
                    try:
                        predicted_revenue = predict_single(package, input_data)
                        
                        st.markdown("<hr>", unsafe_allow_html=True)
                        st.markdown(f"""
                            <div style="background-color: #e8f5e9; padding: 20px; border-radius: 8px; text-align: center; border: 2px solid #81c784;">
                                <h4 style="color: #2e7d32; margin-top: 0;">Predicted Box Office Revenue:</h4>
                                <h2 style="color: #1b5e20; margin-bottom: 0; font-size: 36px; font-weight: 800;">${predicted_revenue:,.2f}</h2>
                            </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Inference error: {e}")
                
                st.markdown('</div>', unsafe_allow_html=True)
