# ============================================================
# train_pipeline.py — Full Training Pipeline Orchestrator
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
Orchestrates the entire ML pipeline from raw data to saved models
and forecast CSVs. Run this script once to:

1. Clean raw CSV data          (data_cleaning.py)
2. Engineer features           (feature_engineering.py)
3. Train XGBoost model         (models.py)
4. Train LSTM model            (models.py)
5. Generate ensemble forecasts (models.py + predictions.py)
6. Save everything to disk     (models, data, forecasts)

Usage:
    python train_pipeline.py
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import joblib

from config import (
    CLEANED_DATA_PATH,
    FEATURED_DATA_PATH,
    FORECAST_PATH,
    ENCODERS_PATH,
    TRAIN_TEST_SPLIT,
    FORECAST_HORIZON,
    LSTM_PARAMS,
    XGB_PARAMS,
)
from data_cleaning import run_cleaning_pipeline
from feature_engineering import build_feature_matrix
from models import (
    train_xgboost,
    predict_xgboost,
    evaluate_xgboost,
    create_sequences,
    train_lstm,
    predict_lstm,
    ensemble_predict,
    save_models,
)


def run_pipeline():
    """
    Execute the complete training pipeline end-to-end.
    
    This function:
    1. Cleans raw data -> event data + continuous time series
    2. Engineers features on the continuous time series
    3. Trains XGBoost on tabular features
    4. Trains LSTM on sequential data
    5. Generates ensemble forecasts for all (State, Disease) groups
    6. Saves models and forecasts to disk
    
    Returns:
        tuple: (event_df, forecast_df)
    """
    start_time = time.time()
    
    print("+" + "=" * 58 + "+")
    print("|  DISEASE OUTBREAK PREDICTION - TRAINING PIPELINE        |")
    print("+" + "=" * 58 + "+")
    
    # ========================================================
    # PHASE 1: DATA CLEANING
    # ========================================================
    # Returns: event-level data (for dashboard) + continuous time series (for ML)
    df_events, df_timeseries = run_cleaning_pipeline()
    
    # Save event data for the dashboard
    df_events.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"\n  [OK] Event data saved: {CLEANED_DATA_PATH}")
    
    # Save time series data
    ts_path = CLEANED_DATA_PATH.replace('.csv', '_timeseries.csv')
    df_timeseries.to_csv(ts_path, index=False)
    print(f"  [OK] Time series data saved: {ts_path}")
    
    # ========================================================
    # PHASE 2: FEATURE ENGINEERING
    # ========================================================
    # Use the continuous time series for feature engineering
    # (ensures lags and rolling means have continuous data)
    df_featured, feature_names, encoders = build_feature_matrix(df_timeseries)
    df_featured.to_csv(FEATURED_DATA_PATH, index=False)
    joblib.dump(encoders, ENCODERS_PATH)
    print(f"\n  [OK] Featured data saved: {FEATURED_DATA_PATH}")
    print(f"  [OK] Encoders saved: {ENCODERS_PATH}")
    
    # ========================================================
    # PHASE 3A: TRAIN XGBOOST
    # ========================================================
    print("\n" + "=" * 60)
    print("PHASE 3A: XGBOOST TRAINING")
    print("=" * 60)
    
    # Prepare tabular features
    X = df_featured[feature_names].values
    y = df_featured['No_of_Cases'].values
    
    # Chronological train/test split (no shuffling for time series!)
    split_idx = int(len(X) * TRAIN_TEST_SPLIT)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\n  Train size: {len(X_train):,} | Test size: {len(X_test):,}")
    
    xgb_model = train_xgboost(X_train, y_train)
    xgb_metrics = evaluate_xgboost(xgb_model, X_test, y_test)
    
    # Compute R-squared for XGBoost
    from sklearn.metrics import r2_score
    xgb_test_preds = xgb_model.predict(X_test)
    xgb_r2 = r2_score(y_test, xgb_test_preds)
    xgb_metrics['R2'] = round(xgb_r2, 4)
    xgb_metrics['Accuracy_Pct'] = round(max(0, xgb_r2 * 100), 2)
    print(f"  [XGBoost] R2 Score: {xgb_r2:.4f} (Accuracy: {xgb_metrics['Accuracy_Pct']:.1f}%)")
    
    # ========================================================
    # PHASE 3B: TRAIN LSTM
    # ========================================================
    print("\n" + "=" * 60)
    print("PHASE 3B: LSTM TRAINING")
    print("=" * 60)
    
    seq_len = LSTM_PARAMS['sequence_length']
    
    # Features for LSTM sequences
    lstm_feature_cols = [
        'No_of_Cases', 'Cases_Lag_1', 'Cases_Lag_2', 'Cases_Lag_3',
        'Cases_RollingMean_3', 'Cases_RollingMean_4',
        'Cases_RollingStd_4', 'Week_Sin', 'Week_Cos',
        'State_Encoded', 'Disease_Encoded',
    ]
    lstm_feature_cols = [c for c in lstm_feature_cols if c in df_featured.columns]
    
    sequences, targets = create_sequences(
        df_featured, lstm_feature_cols,
        seq_len=seq_len,
        forecast_horizon=FORECAST_HORIZON,
    )
    
    lstm_model = None
    lstm_metrics = {}
    if len(sequences) > 0:
        # --- Log-transform targets for better learning ---
        # The data is ~96% zeros. log1p compresses the range:
        #   0 -> 0, 1 -> 0.69, 10 -> 2.40, 100 -> 4.62, 500 -> 6.22
        # This helps the LSTM learn meaningful patterns instead of predicting all zeros
        log_targets = np.log1p(targets)
        
        # Split: 70% train, 15% val, 15% test
        n = len(sequences)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)
        
        train_seq = sequences[:train_end]
        train_tgt = log_targets[:train_end]
        val_seq = sequences[train_end:val_end]
        val_tgt = log_targets[train_end:val_end]
        test_seq = sequences[val_end:]
        test_tgt_log = log_targets[val_end:]
        test_tgt_raw = targets[val_end:]  # Keep raw for evaluation
        
        print(f"\n  Train: {len(train_seq):,} | Val: {len(val_seq):,} | Test: {len(test_seq):,}")
        print(f"  Target transform: log1p (raw range: 0-{targets.max():.0f} -> log range: 0-{log_targets.max():.2f})")
        
        lstm_model = train_lstm(
            train_seq, train_tgt,
            val_sequences=val_seq, val_targets=val_tgt
        )
        
        lstm_metrics = {}
        if len(test_seq) > 0:
            # Predict in log-space, then inverse transform
            lstm_preds_log = predict_lstm(lstm_model, test_seq)
            # Clamp to prevent expm1 overflow (max ~2981 cases)
            lstm_preds_log = np.clip(lstm_preds_log, 0, 8.0)
            lstm_preds = np.expm1(lstm_preds_log)
            lstm_preds = np.maximum(lstm_preds, 0)
            
            lstm_mae = np.mean(np.abs(test_tgt_raw - lstm_preds))
            lstm_rmse = np.sqrt(np.mean((test_tgt_raw - lstm_preds) ** 2))
            # R2 on flattened predictions
            from sklearn.metrics import r2_score
            lstm_r2 = r2_score(test_tgt_raw.flatten(), lstm_preds.flatten())
            lstm_metrics = {
                'MAE': round(float(lstm_mae), 2),
                'RMSE': round(float(lstm_rmse), 2),
                'R2': round(float(lstm_r2), 4),
                'Accuracy_Pct': round(max(0, lstm_r2 * 100), 2),
            }
            print(f"\n  [LSTM] Test MAE: {lstm_mae:.2f}")
            print(f"  [LSTM] Test RMSE: {lstm_rmse:.2f}")
            print(f"  [LSTM] R2 Score: {lstm_r2:.4f} (Accuracy: {lstm_metrics['Accuracy_Pct']:.1f}%)")
    else:
        print("\n  [Warning] Not enough data for LSTM sequences. Using XGBoost only.")
        lstm_metrics = {}
    
    # --- Save model metrics to JSON for dashboard display ---
    metrics_data = {
        'xgboost': {k: round(float(v), 4) for k, v in xgb_metrics.items()},
        'lstm': lstm_metrics,
        'data_stats': {
            'total_events': len(df_events),
            'total_timeseries': len(df_timeseries),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'lstm_train_seq': len(train_seq) if len(sequences) > 0 else 0,
            'lstm_test_seq': len(test_seq) if len(sequences) > 0 else 0,
            'num_features': len(feature_names),
            'states': int(df_events['State'].nunique()),
            'diseases': int(df_events['Disease'].nunique()),
        },
        'training_time': 0,  # Will be updated at the end
    }
    
    # Save models
    if lstm_model:
        save_models(xgb_model, lstm_model)
    else:
        from config import XGB_MODEL_PATH
        joblib.dump(xgb_model, XGB_MODEL_PATH)
    
    # ========================================================
    # PHASE 4: GENERATE FORECASTS
    # ========================================================
    print("\n" + "=" * 60)
    print("PHASE 4: GENERATING FORECASTS")
    print("=" * 60)
    
    forecast_rows = []
    
    # For each unique (State, Disease), predict next 3 weeks
    groups = df_featured.groupby(['State', 'Disease'])
    
    for (state, disease), group in groups:
        group = group.sort_values(['Year', 'Week'])
        
        if len(group) < 2:
            continue
        
        last_row = group.iloc[-1]
        
        # --- XGBoost: multi-step iterative prediction ---
        xgb_features = last_row[feature_names].values.reshape(1, -1)
        
        xgb_preds_multi = []
        current_features = xgb_features.copy().astype(float)
        for step in range(FORECAST_HORIZON):
            pred = predict_xgboost(xgb_model, current_features)[0]
            xgb_preds_multi.append(pred)
            # Shift lags for next step
            lag_indices = []
            for i in [1, 2, 3]:
                col_name = f'Cases_Lag_{i}'
                if col_name in feature_names:
                    lag_indices.append(feature_names.index(col_name))
            if len(lag_indices) >= 3:
                current_features[0, lag_indices[2]] = current_features[0, lag_indices[1]]
                current_features[0, lag_indices[1]] = current_features[0, lag_indices[0]]
                current_features[0, lag_indices[0]] = pred
        
        xgb_preds_arr = np.array(xgb_preds_multi)
        
        # --- LSTM prediction (if model available and enough history) ---
        if lstm_model and len(group) >= seq_len:
            lstm_features = group[lstm_feature_cols].values[-seq_len:]
            lstm_input = lstm_features.reshape(1, seq_len, -1).astype(np.float32)
            lstm_preds_log = predict_lstm(lstm_model, lstm_input)[0]
            # Inverse log1p transform (clamp to prevent overflow)
            lstm_preds_log = np.clip(lstm_preds_log, 0, 8.0)
            lstm_preds_arr = np.maximum(np.expm1(lstm_preds_log), 0)
        else:
            lstm_preds_arr = xgb_preds_arr  # Fallback to XGBoost only
        
        # --- Ensemble ---
        ensemble_preds = ensemble_predict(xgb_preds_arr, lstm_preds_arr)
        
        # Get the most recent districts affected from event data
        recent_districts = df_events[
            (df_events['State'] == state) & (df_events['Disease'] == disease)
        ]['District'].unique()
        district_str = ', '.join(sorted(recent_districts)[:5]) if len(recent_districts) > 0 else 'Multiple'
        
        row = {
            'State': state,
            'District': district_str,
            'Disease': disease,
            'Predicted_Cases_Week1': round(float(ensemble_preds[0]), 1),
            'Predicted_Cases_Week2': round(float(ensemble_preds[1]), 1) if len(ensemble_preds) > 1 else 0,
            'Predicted_Cases_Week3': round(float(ensemble_preds[2]), 1) if len(ensemble_preds) > 2 else 0,
        }
        forecast_rows.append(row)
    
    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df['Predicted_Total'] = (
        forecast_df['Predicted_Cases_Week1'] +
        forecast_df['Predicted_Cases_Week2'] +
        forecast_df['Predicted_Cases_Week3']
    )
    
    forecast_df = forecast_df.sort_values('Predicted_Total', ascending=False)
    forecast_df = forecast_df.reset_index(drop=True)
    
    # Save forecasts
    forecast_df.to_csv(FORECAST_PATH, index=False)
    print(f"\n  [OK] Forecasts saved: {FORECAST_PATH}")
    print(f"  Total forecast rows: {len(forecast_df):,}")
    print(f"\n  Top 10 predicted outbreaks:")
    if len(forecast_df) > 0:
        print(forecast_df.head(10)[['State', 'Disease', 'Predicted_Cases_Week1',
              'Predicted_Cases_Week2', 'Predicted_Cases_Week3', 'Predicted_Total']].to_string())
    
    # ========================================================
    # SAVE METRICS & SUMMARY
    # ========================================================
    elapsed = time.time() - start_time
    metrics_data['training_time'] = round(elapsed, 1)
    
    metrics_path = os.path.join(os.path.dirname(CLEANED_DATA_PATH), 'model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)
    print(f"\n  [OK] Model metrics saved: {metrics_path}")
    print(f"\n{'=' * 60}")
    print(f"PIPELINE COMPLETE - Total time: {elapsed:.1f}s")
    print(f"{'=' * 60}")
    print(f"  Cleaned data:   {CLEANED_DATA_PATH}")
    print(f"  Featured data:  {FEATURED_DATA_PATH}")
    print(f"  Forecasts:      {FORECAST_PATH}")
    print(f"  XGBoost model:  saved [OK]")
    if lstm_model:
        print(f"  LSTM model:     saved [OK]")
    print(f"\n  Run the dashboard:  streamlit run app.py")
    
    return df_events, forecast_df


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    run_pipeline()
