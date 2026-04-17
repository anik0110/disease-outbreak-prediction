# ============================================================
# feature_engineering.py — Phase 2: Spatio-Temporal Features
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
Generates all features needed for the ML models:
1. Lag features (1, 2, 3 weeks) — previous case counts
2. Rolling statistics (3-week, 4-week moving averages)
3. Cyclical time features (sin/cos of week number)
4. Categorical encoding (State, District, Disease)

All features are computed per-group (State, District, Disease)
to maintain spatio-temporal integrity.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import CLEANED_DATA_PATH, FEATURED_DATA_PATH


# ============================================================
# LAG FEATURES
# ============================================================

def add_lag_features(df, target_col='No_of_Cases', lags=[1, 2, 3]):
    """
    Add lagged versions of the target variable as new features.
    
    For each group (State, District, Disease), create columns
    like Cases_Lag_1, Cases_Lag_2, Cases_Lag_3 that represent
    the case count from 1, 2, 3 weeks ago respectively.
    
    This captures the autoregressive nature of disease spread:
    "If there were many cases last week, there will likely
     be cases this week too."
    
    Args:
        df (pd.DataFrame): Cleaned data sorted chronologically.
        target_col (str): Column to create lags for.
        lags (list[int]): List of lag periods (in weeks).
    
    Returns:
        pd.DataFrame: DataFrame with new lag columns added.
    """
    print("  Adding lag features:", lags)
    df = df.copy()
    
    # Group by spatial-disease unit for proper lagging
    group_cols = ['State', 'Disease']
    
    for lag in lags:
        col_name = f'Cases_Lag_{lag}'
        df[col_name] = df.groupby(group_cols)[target_col].shift(lag)
        print(f"    → {col_name} created (NaN count: {df[col_name].isna().sum()})")
    
    return df


# ============================================================
# ROLLING MEAN FEATURES
# ============================================================

def add_rolling_features(df, target_col='No_of_Cases', windows=[3, 4]):
    """
    Add rolling mean statistics to capture recent trends.
    
    A 3-week rolling mean smooths out weekly noise and
    reveals the underlying trend. A 4-week mean provides
    an even smoother monthly perspective.
    
    Args:
        df (pd.DataFrame): DataFrame with chronological data.
        target_col (str): Column to compute rolling stats for.
        windows (list[int]): Rolling window sizes (weeks).
    
    Returns:
        pd.DataFrame: DataFrame with new rolling columns.
    """
    print("  Adding rolling mean features:", windows)
    df = df.copy()
    
    group_cols = ['State', 'Disease']
    
    for window in windows:
        col_name = f'Cases_RollingMean_{window}'
        # min_periods=1 allows partial windows at the start
        df[col_name] = df.groupby(group_cols)[target_col].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        print(f"    → {col_name} created")
    
    # Add rolling standard deviation for volatility measure
    col_name = 'Cases_RollingStd_4'
    df[col_name] = df.groupby(group_cols)[target_col].transform(
        lambda x: x.rolling(window=4, min_periods=1).std()
    )
    # Fill NaN std with 0 (single-point windows)
    df[col_name] = df[col_name].fillna(0)
    print(f"    → {col_name} created (volatility measure)")
    
    return df


# ============================================================
# CYCLICAL TIME FEATURES
# ============================================================

def add_cyclical_features(df, week_col='Week'):
    """
    Add sine and cosine transformations of the week number.
    
    Disease outbreaks often follow seasonal patterns (e.g.,
    dengue peaks during monsoon). Linear week numbers don't
    capture this cyclicity — week 52 is actually close to
    week 1, not far from it.
    
    Sine/cosine encoding solves this:
        Week_Sin = sin(2π × Week / 52)
        Week_Cos = cos(2π × Week / 52)
    
    Together they form a smooth circular representation.
    
    Args:
        df (pd.DataFrame): DataFrame with a Week column.
        week_col (str): Name of the week number column.
    
    Returns:
        pd.DataFrame: DataFrame with Week_Sin and Week_Cos added.
    """
    print("  Adding cyclical time features (sin/cos of week)...")
    df = df.copy()
    
    # 52 weeks in a year for the full cycle
    df['Week_Sin'] = np.sin(2 * np.pi * df[week_col] / 52)
    df['Week_Cos'] = np.cos(2 * np.pi * df[week_col] / 52)
    
    print(f"    → Week_Sin and Week_Cos created")
    
    return df


# ============================================================
# CATEGORICAL ENCODING
# ============================================================

def encode_categorical(df, columns=None):
    """
    Label-encode categorical columns for XGBoost compatibility.
    
    XGBoost requires numeric inputs, so we convert State,
    District, and Disease to integer labels. The encoders
    are returned for inverse transformation during prediction.
    
    Args:
        df (pd.DataFrame): DataFrame with categorical columns.
        columns (list[str]): Columns to encode.
    
    Returns:
        tuple: (encoded_df, dict_of_encoders)
            - encoded_df has new columns: State_Encoded, etc.
            - encoders dict maps column name → fitted LabelEncoder
    """
    # Dynamically determine which columns to encode
    if columns is None:
        columns = [c for c in ['State', 'District', 'Disease'] if c in df.columns]
    print("  Encoding categorical features:", columns)
    df = df.copy()
    encoders = {}
    
    for col in columns:
        le = LabelEncoder()
        encoded_col = f'{col}_Encoded'
        df[encoded_col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"    → {encoded_col}: {len(le.classes_)} unique values")
    
    return df, encoders


# ============================================================
# MASTER FEATURE BUILDER
# ============================================================

def build_feature_matrix(df):
    """
    Orchestrate all feature engineering steps and produce
    the final feature matrix ready for model training.
    
    Pipeline:
    1. Add lag features (1, 2, 3 weeks)
    2. Add rolling means (3-week, 4-week)
    3. Add cyclical time features
    4. Encode categorical variables
    5. Drop rows with NaN from lagging (first few weeks per group)
    6. Define feature columns and target
    
    Args:
        df (pd.DataFrame): Cleaned data from Phase 1.
    
    Returns:
        tuple: (featured_df, feature_names, encoders)
            - featured_df: Full DataFrame with all features
            - feature_names: List of column names to use as model input
            - encoders: Dict of fitted LabelEncoders
    """
    print("\n" + "=" * 60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("=" * 60)
    
    # Ensure chronological order within each group
    df = df.sort_values(['State', 'Disease', 'Year', 'Week'])
    df = df.reset_index(drop=True)
    
    group_cols = ['State', 'Disease']
    
    # --- Step 1: Lag features (expanded range) ---
    print("\n[Step 1] Lag features:")
    df = add_lag_features(df, lags=[1, 2, 3, 4, 6, 8])
    
    # --- Step 2: Rolling statistics (expanded windows) ---
    print("\n[Step 2] Rolling statistics:")
    df = add_rolling_features(df, windows=[3, 4, 8])
    
    # --- Step 3: Momentum features ---
    print("\n[Step 3] Momentum features:")
    # Week-over-week change (velocity of outbreak)
    df['Cases_Diff_1'] = df.groupby(group_cols)['No_of_Cases'].diff(1)
    df['Cases_Diff_1'] = df['Cases_Diff_1'].fillna(0)
    print("    -> Cases_Diff_1 created (week-over-week change)")
    
    # Acceleration (change in change)
    df['Cases_Diff_2'] = df.groupby(group_cols)['Cases_Diff_1'].diff(1)
    df['Cases_Diff_2'] = df['Cases_Diff_2'].fillna(0)
    print("    -> Cases_Diff_2 created (acceleration)")
    
    # Exponential moving average (more weight on recent weeks)
    df['Cases_EMA_4'] = df.groupby(group_cols)['No_of_Cases'].transform(
        lambda x: x.ewm(span=4, adjust=False).mean()
    )
    print("    -> Cases_EMA_4 created (exponential moving avg)")
    
    # Binary outbreak indicator (cases > 0)
    df['Outbreak_Active'] = (df['No_of_Cases'] > 0).astype(float)
    print("    -> Outbreak_Active created (binary indicator)")
    
    # Rolling max (captures peak severity)
    df['Cases_RollingMax_4'] = df.groupby(group_cols)['No_of_Cases'].transform(
        lambda x: x.rolling(window=4, min_periods=1).max()
    )
    print("    -> Cases_RollingMax_4 created (rolling peak)")
    
    # --- Step 4: Cyclical time encoding ---
    print("\n[Step 4] Cyclical time features:")
    df = add_cyclical_features(df)
    
    # --- Step 5: Categorical encoding ---
    print("\n[Step 5] Categorical encoding:")
    df, encoders = encode_categorical(df)
    
    # --- Step 6: Drop NaN rows from lagging ---
    print("\n[Step 6] Handling NaN from lag operations...")
    rows_before = len(df)
    lag_cols = [c for c in df.columns if 'Lag_' in c]
    df = df.dropna(subset=lag_cols)
    rows_after = len(df)
    print(f"    Dropped {rows_before - rows_after} rows with NaN lags")
    print(f"    Remaining rows: {rows_after:,}")
    
    # --- Step 7: Define feature columns ---
    feature_names = [
        # Lag features (autoregressive)
        'Cases_Lag_1', 'Cases_Lag_2', 'Cases_Lag_3',
        'Cases_Lag_4', 'Cases_Lag_6', 'Cases_Lag_8',
        # Rolling statistics 
        'Cases_RollingMean_3', 'Cases_RollingMean_4', 'Cases_RollingMean_8',
        'Cases_RollingStd_4',
        # Momentum features
        'Cases_Diff_1', 'Cases_Diff_2',
        'Cases_EMA_4',
        'Outbreak_Active', 'Cases_RollingMax_4',
        # Time features
        'Week_Sin', 'Week_Cos',
        # Categorical
        'State_Encoded', 'Disease_Encoded',
    ]
    # Add District_Encoded only if it exists
    if 'District_Encoded' in df.columns:
        feature_names.append('District_Encoded')
    
    print(f"\n  Feature columns ({len(feature_names)}):") 
    for f in feature_names:
        print(f"    -> {f}")
    
    print(f"\n{'=' * 60}")
    print(f"FEATURE ENGINEERING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Total features:  {len(feature_names)}")
    print(f"  Total samples:   {len(df):,}")
    
    return df, feature_names, encoders


# ============================================================
# STANDALONE EXECUTION
# ============================================================
if __name__ == "__main__":
    # Load cleaned data and run feature engineering
    print("Loading cleaned data...")
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=['Date'])
    
    df_featured, features, encoders = build_feature_matrix(df)
    
    # Save featured data
    df_featured.to_csv(FEATURED_DATA_PATH, index=False)
    print(f"\nFeatured data saved to: {FEATURED_DATA_PATH}")
    print(f"\nSample (first 5 rows, feature columns only):")
    print(df_featured[features].head().to_string())
