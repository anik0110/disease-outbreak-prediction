# ============================================================
# predictions.py — Phase 4: Output Generation
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
Provides high-level functions to generate actionable insights:
1. get_top_k_regions() — Find regions with highest predicted surge
2. get_forecast_trends() — Compute % change predictions
3. generate_alerts() — Flag high-risk regions exceeding thresholds
"""

import numpy as np
import pandas as pd

from config import DEFAULT_TOP_K, ALERT_THRESHOLD, FORECAST_HORIZON


# ============================================================
# TOP-K MOST AFFECTED REGIONS
# ============================================================

def get_top_k_regions(forecast_df, disease=None, k=None):
    """
    Return the top K states and districts predicted to have
    the highest case surge in the next forecast window.
    
    This function identifies the regions most likely to
    experience outbreaks, enabling proactive resource
    allocation and response planning.
    
    Args:
        forecast_df (pd.DataFrame): DataFrame with columns:
            [State, District, Disease, Predicted_Cases_Week1,
             Predicted_Cases_Week2, Predicted_Cases_Week3]
        disease (str): Filter by specific disease. None = all diseases.
        k (int): Number of top regions to return. Defaults to config value.
    
    Returns:
        pd.DataFrame: Top K regions sorted by total predicted cases,
                      with columns: [Rank, State, District, Disease,
                      Predicted_Total, Week1, Week2, Week3]
    """
    if k is None:
        k = DEFAULT_TOP_K
    
    df = forecast_df.copy()
    
    # --- Filter by disease if specified ---
    if disease and disease != "All":
        df = df[df['Disease'] == disease]
    
    if df.empty:
        print(f"  [Warning] No forecast data found for disease: {disease}")
        return pd.DataFrame()
    
    # --- Compute total predicted cases across forecast window ---
    pred_cols = [c for c in df.columns if c.startswith('Predicted_Cases_Week')]
    if not pred_cols:
        # Fallback: use Predicted_Cases column directly
        pred_cols = ['Predicted_Cases']
    
    df['Predicted_Total'] = df[pred_cols].sum(axis=1)
    
    # --- Sort by total predicted cases (descending) ---
    df = df.sort_values('Predicted_Total', ascending=False)
    
    # --- Take top K ---
    top_k = df.head(k).copy()
    top_k['Rank'] = range(1, len(top_k) + 1)
    
    # Select output columns
    output_cols = ['Rank', 'State', 'District', 'Disease', 'Predicted_Total']
    output_cols += [c for c in pred_cols if c in top_k.columns]
    
    return top_k[output_cols].reset_index(drop=True)


# ============================================================
# FORECAST TRENDS (% CHANGE)
# ============================================================

def get_forecast_trends(forecast_df, historical_df, window=3):
    """
    Compute percentage increase/decrease predictions for
    the next 2-3 weeks compared to the recent historical period.
    
    This shows whether each region's outbreak is escalating,
    stable, or declining — critical for resource prioritization.
    
    Calculation:
        Pct_Change = ((Predicted_Avg - Recent_Avg) / Recent_Avg) × 100
    
    Args:
        forecast_df (pd.DataFrame): Predicted future cases.
        historical_df (pd.DataFrame): Clean historical data.
        window (int): Number of recent weeks to compare against.
    
    Returns:
        pd.DataFrame: Trend analysis with columns:
            [State, District, Disease, Recent_Avg_Cases,
             Predicted_Avg_Cases, Pct_Change, Trend]
    """
    # --- Calculate recent historical average per region ---
    # Get the most recent `window` weeks of actual data
    hist = historical_df.copy()
    
    # Find the latest week in historical data
    hist['YearWeek'] = hist['Year'] * 100 + hist['Week']
    max_yearweek = hist['YearWeek'].max()
    
    # Get unique year-weeks sorted descending, take the last `window`
    recent_yearweeks = sorted(hist['YearWeek'].unique(), reverse=True)[:window]
    
    recent_data = hist[hist['YearWeek'].isin(recent_yearweeks)]
    
    # Average cases per region in recent period
    recent_avg = recent_data.groupby(
        ['State', 'District', 'Disease'], as_index=False
    ).agg(Recent_Avg_Cases=('No_of_Cases', 'mean'))
    
    # --- Calculate predicted average per region ---
    fcast = forecast_df.copy()
    pred_cols = [c for c in fcast.columns if c.startswith('Predicted_Cases_Week')]
    
    if pred_cols:
        fcast['Predicted_Avg_Cases'] = fcast[pred_cols].mean(axis=1)
    elif 'Predicted_Cases' in fcast.columns:
        fcast['Predicted_Avg_Cases'] = fcast['Predicted_Cases']
    else:
        fcast['Predicted_Avg_Cases'] = 0
    
    pred_avg = fcast.groupby(
        ['State', 'District', 'Disease'], as_index=False
    ).agg(Predicted_Avg_Cases=('Predicted_Avg_Cases', 'mean'))
    
    # --- Merge and compute % change ---
    trends = recent_avg.merge(
        pred_avg,
        on=['State', 'District', 'Disease'],
        how='outer'
    )
    
    # Fill NaN with 0
    trends['Recent_Avg_Cases'] = trends['Recent_Avg_Cases'].fillna(0)
    trends['Predicted_Avg_Cases'] = trends['Predicted_Avg_Cases'].fillna(0)
    
    # Compute percentage change (avoid division by zero)
    trends['Pct_Change'] = np.where(
        trends['Recent_Avg_Cases'] > 0,
        ((trends['Predicted_Avg_Cases'] - trends['Recent_Avg_Cases'])
         / trends['Recent_Avg_Cases'] * 100),
        np.where(trends['Predicted_Avg_Cases'] > 0, 100.0, 0.0)
    )
    
    # Round for readability
    trends['Pct_Change'] = trends['Pct_Change'].round(1)
    trends['Recent_Avg_Cases'] = trends['Recent_Avg_Cases'].round(1)
    trends['Predicted_Avg_Cases'] = trends['Predicted_Avg_Cases'].round(1)
    
    # --- Assign trend labels ---
    def classify_trend(pct):
        if pct > 50:
            return "🔴 Surge"
        elif pct > 20:
            return "🟠 Rising"
        elif pct > -10:
            return "🟡 Stable"
        elif pct > -30:
            return "🟢 Declining"
        else:
            return "🔵 Sharp Decline"
    
    trends['Trend'] = trends['Pct_Change'].apply(classify_trend)
    
    # Sort by pct change descending (surging regions first)
    trends = trends.sort_values('Pct_Change', ascending=False)
    trends = trends.reset_index(drop=True)
    
    return trends


# ============================================================
# HIGH-RISK ALERTS
# ============================================================

def generate_alerts(forecast_df, historical_df, threshold=None):
    """
    Flag regions where predicted case surge exceeds a threshold.
    
    A region is flagged as "High Risk" if:
        Predicted_Avg / Recent_Avg > threshold
    
    Default threshold is 1.5 (50% surge).
    
    Args:
        forecast_df (pd.DataFrame): Predicted future cases.
        historical_df (pd.DataFrame): Historical actual data.
        threshold (float): Surge ratio threshold. Default from config.
    
    Returns:
        pd.DataFrame: High-risk regions with alert details.
    """
    if threshold is None:
        threshold = ALERT_THRESHOLD
    
    # Get trends
    trends = get_forecast_trends(forecast_df, historical_df)
    
    # Flag high-risk: predicted is > threshold × recent
    high_risk = trends[
        trends['Predicted_Avg_Cases'] > threshold * trends['Recent_Avg_Cases']
    ].copy()
    
    # Also include regions with very high absolute predicted cases
    # even if they're new (no historical data)
    new_outbreaks = trends[
        (trends['Recent_Avg_Cases'] == 0) &
        (trends['Predicted_Avg_Cases'] > 0)
    ]
    
    alerts = pd.concat([high_risk, new_outbreaks]).drop_duplicates()
    alerts['Alert_Level'] = alerts['Pct_Change'].apply(
        lambda x: 'CRITICAL' if x > 100 else ('HIGH' if x > 50 else 'MODERATE')
    )
    
    alerts = alerts.sort_values('Pct_Change', ascending=False)
    
    return alerts.reset_index(drop=True)


# ============================================================
# STATE-LEVEL AGGREGATION
# ============================================================

def get_state_summary(forecast_df, historical_df):
    """
    Aggregate forecasts at the state level for the map view.
    
    Args:
        forecast_df (pd.DataFrame): Predicted data.
        historical_df (pd.DataFrame): Historical data.
    
    Returns:
        pd.DataFrame: State-level summary with predicted totals.
    """
    fcast = forecast_df.copy()
    pred_cols = [c for c in fcast.columns if c.startswith('Predicted_Cases_Week')]
    
    if pred_cols:
        fcast['Predicted_Total'] = fcast[pred_cols].sum(axis=1)
    elif 'Predicted_Cases' in fcast.columns:
        fcast['Predicted_Total'] = fcast['Predicted_Cases']
    else:
        fcast['Predicted_Total'] = 0
    
    state_summary = fcast.groupby('State', as_index=False).agg(
        Total_Predicted_Cases=('Predicted_Total', 'sum'),
        Num_Districts_Affected=('District', 'nunique'),
        Num_Diseases=('Disease', 'nunique'),
    )
    
    state_summary = state_summary.sort_values(
        'Total_Predicted_Cases', ascending=False
    )
    
    return state_summary.reset_index(drop=True)
