"""
Preprocessing utilities for the Movie Box Office Revenue Prediction project.
This module handles duplicate removal, missing value imputation, and categorical encoding.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import logging

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Identifies and removes duplicate rows from the DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        tuple[pd.DataFrame, int]: Preprocessed DataFrame and number of duplicates removed.
    """
    try:
        initial_rows = len(df)
        df_cleaned = df.drop_duplicates().copy()
        removed_count = initial_rows - len(df_cleaned)
        logger.info(f"Removed {removed_count} duplicate rows.")
        return df_cleaned, removed_count
    except Exception as e:
        logger.error(f"Error removing duplicates: {e}")
        raise e

def impute_missing_values(df: pd.DataFrame, column: str, strategy: str) -> pd.DataFrame:
    """
    Fills missing values in a specific column based on the chosen strategy.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        column (str): Name of the column to impute.
        strategy (str): Imputation strategy - 'Mean', 'Median', 'Mode', or 'Drop Rows'.
        
    Returns:
        pd.DataFrame: DataFrame with missing values handled.
    """
    try:
        df_imputed = df.copy()
        if df_imputed[column].isnull().sum() == 0:
            logger.info(f"Column '{column}' has no missing values.")
            return df_imputed

        if strategy == 'Mean':
            if pd.api.types.is_numeric_dtype(df_imputed[column]):
                fill_value = df_imputed[column].mean()
                df_imputed[column] = df_imputed[column].fillna(fill_value)
            else:
                logger.warning(f"Mean strategy not applicable for non-numeric column '{column}'.")
        elif strategy == 'Median':
            if pd.api.types.is_numeric_dtype(df_imputed[column]):
                fill_value = df_imputed[column].median()
                df_imputed[column] = df_imputed[column].fillna(fill_value)
            else:
                logger.warning(f"Median strategy not applicable for non-numeric column '{column}'.")
        elif strategy == 'Mode':
            if not df_imputed[column].mode().empty:
                fill_value = df_imputed[column].mode()[0]
                df_imputed[column] = df_imputed[column].fillna(fill_value)
        elif strategy == 'Drop Rows':
            df_imputed = df_imputed.dropna(subset=[column])
            logger.info(f"Dropped rows with missing values in '{column}'.")
        else:
            logger.error(f"Unsupported strategy '{strategy}' for column '{column}'.")

        logger.info(f"Imputed missing values in '{column}' using '{strategy}'.")
        return df_imputed
    except Exception as e:
        logger.error(f"Error handling missing values for column '{column}': {e}")
        raise e

def encode_categorical_columns(df: pd.DataFrame, categorical_cols: list[str]) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Fits LabelEncoders on selected categorical columns and transforms the DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        categorical_cols (list[str]): List of categorical columns to encode.
        
    Returns:
        tuple[pd.DataFrame, dict[str, LabelEncoder]]: Encoded DataFrame and a dictionary mapping column names to LabelEncoders.
    """
    try:
        df_encoded = df.copy()
        encoders = {}
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                # Handle potential NaN values temporarily before encoding
                df_encoded[col] = df_encoded[col].astype(str)
                df_encoded[col] = le.fit_transform(df_encoded[col])
                encoders[col] = le
                logger.info(f"Encoded column '{col}' with classes: {le.classes_}")
        return df_encoded, encoders
    except Exception as e:
        logger.error(f"Error encoding categorical features: {e}")
        raise e

def get_dataset_stats(df: pd.DataFrame) -> dict:
    """
    Returns high-level statistics and metadata of the dataset.
    """
    stats = {
        "num_rows": len(df),
        "num_cols": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": df.duplicated().sum(),
        "columns_info": [{"name": col, "dtype": str(dtype), "missing": int(df[col].isnull().sum())} 
                         for col, dtype in zip(df.columns, df.dtypes)]
    }
    return stats
