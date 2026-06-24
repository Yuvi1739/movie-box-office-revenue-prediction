"""
Training utilities for the Movie Box Office Revenue Prediction project.
Handles model training, evaluation, saving, loading, and batch/single predictions.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import logging

logger = logging.getLogger(__name__)

def train_movie_model(
    df: pd.DataFrame, 
    features: list[str], 
    target: str, 
    test_size: float = 0.2, 
    random_state: int = 42,
    n_estimators: int = 100,
    max_depth: int = None,
    min_samples_split: int = 2
) -> tuple[RandomForestRegressor, dict, dict]:
    """
    Splits the data, trains a Random Forest Regressor, and evaluates it.
    
    Args:
        df (pd.DataFrame): Preprocessed and encoded DataFrame.
        features (list[str]): Predictor feature column names.
        target (str): Target column name.
        test_size (float): Proportion of dataset to include in the test split.
        random_state (int): Seed for reproducibility.
        n_estimators (int): Number of trees in the forest.
        max_depth (int): Maximum depth of the tree.
        min_samples_split (int): Minimum number of samples required to split an internal node.
        
    Returns:
        tuple[RandomForestRegressor, dict, dict]: 
            - Trained model
            - Dictionary of evaluation metrics on test set
            - Dictionary containing split datasets (X_train, X_test, y_train, y_test)
    """
    try:
        X = df[features]
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )
        
        logger.info(f"Training Random Forest with {n_estimators} estimators...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        metrics = {
            "R2": float(r2),
            "MAE": float(mae),
            "RMSE": float(rmse)
        }
        
        splits = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred
        }
        
        logger.info(f"Model trained successfully. Test R2: {r2:.4f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}")
        return model, metrics, splits
        
    except Exception as e:
        logger.error(f"Error training Random Forest model: {e}")
        raise e

def save_model_package(
    model: RandomForestRegressor, 
    encoders: dict, 
    features: list[str], 
    target: str, 
    metrics: dict,
    filepath: str
) -> None:
    """
    Saves a self-contained model package (model, encoders, metadata) to disk.
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        package = {
            "model": model,
            "encoders": encoders,
            "features": features,
            "target": target,
            "metrics": metrics
        }
        joblib.dump(package, filepath)
        logger.info(f"Model package saved successfully to {filepath}")
    except Exception as e:
        logger.error(f"Error saving model package: {e}")
        raise e

def load_model_package(filepath: str) -> dict:
    """
    Loads a self-contained model package from disk.
    """
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found at: {filepath}")
        package = joblib.load(filepath)
        logger.info(f"Model package loaded successfully from {filepath}")
        return package
    except Exception as e:
        logger.error(f"Error loading model package: {e}")
        raise e

def predict_single(package: dict, raw_input: dict) -> float:
    """
    Processes a single raw prediction input, encodes categories, and makes a prediction.
    
    Args:
        package (dict): The loaded model package dictionary.
        raw_input (dict): Key-value pairs representing the input features.
        
    Returns:
        float: Predicted box office revenue.
    """
    try:
        model = package["model"]
        encoders = package["encoders"]
        features = package["features"]
        
        # Build single row dataframe
        df_inst = pd.DataFrame([raw_input])
        
        # Apply encoding based on package encoders
        for col, le in encoders.items():
            if col in df_inst.columns:
                val = str(df_inst.loc[0, col])
                # If value is unseen in the original classes, pick the most common one or default to first
                if val in le.classes_:
                    df_inst[col] = le.transform([val])[0]
                else:
                    logger.warning(f"Unseen category '{val}' for column '{col}'. Using fallback encoding.")
                    # Use fallback to the first category class or similar
                    df_inst[col] = 0
                    
        # Extract features in correct order
        X_inst = df_inst[features]
        
        prediction = model.predict(X_inst)[0]
        return float(prediction)
    except Exception as e:
        logger.error(f"Error during single prediction: {e}")
        raise e
