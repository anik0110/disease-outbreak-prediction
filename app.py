# ============================================================
# app.py — Phase 5: Streamlit Dashboard UI
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
Premium Streamlit dashboard featuring:
1. Sidebar — Disease, State, K selection, forecast window
2. KPI Metric Cards — Total predicted cases, high-risk alerts
3. Interactive Folium Heatmap — State-level outbreak density
4. Time-Series Chart — Historical vs. forecasted (Plotly)
5. Top-K Table — Most affected regions
6. Trend Analysis — % change bar chart

Launch:
    streamlit run app.py
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium.plugins import HeatMap
import streamlit as st
from streamlit_folium import st_folium

from config import (
    CLEANED_DATA_PATH,
    FORECAST_PATH,
    GEOJSON_PATH,
    DEFAULT_TOP_K,
    FORECAST_HORIZON,
)
from predictions import (
    get_top_k_regions,
    get_forecast_trends,
    generate_alerts,
    get_state_summary,
)


# ============================================================
# PAGE CONFIG & CUSTOM CSS
# ============================================================
st.set_page_config(
    page_title="Disease Outbreak Prediction System",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Premium Dark Theme CSS ---
st.markdown("""
<style>
    /* ---- Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* ---- Global ---- */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* ---- Header ---- */
    .dashboard-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .dashboard-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 100%;
        height: 200%;
        background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 60%);
    }
    .dashboard-header h1 {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
        position: relative;
        z-index: 1;
    }
    .dashboard-header p {
        color: rgba(255,255,255,0.7);
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
        position: relative;
        z-index: 1;
    }
    
    /* ---- KPI Cards ---- */
    .kpi-card {
        background: linear-gradient(145deg, #1e1e2f 0%, #2a2a40 100%);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    .kpi-card:hover {
        border-color: rgba(99,102,241,0.5);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.15);
    }
    .kpi-card .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0.3rem 0;
    }
    .kpi-card .kpi-label {
        font-size: 0.8rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }
    .kpi-card .kpi-icon {
        font-size: 1.5rem;
        margin-bottom: 0.3rem;
    }
    
    /* ---- Alert Cards ---- */
    .alert-critical {
        background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 100%);
        border: 1px solid #ef4444;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        color: #fca5a5;
        font-size: 0.85rem;
    }
    .alert-high {
        background: linear-gradient(135deg, #431407 0%, #7c2d12 100%);
        border: 1px solid #f97316;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        color: #fed7aa;
        font-size: 0.85rem;
    }
    
    /* ---- Section Headers ---- */
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(99,102,241,0.3);
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label {
        color: rgba(255,255,255,0.8) !important;
        font-weight: 600;
    }
    
    /* ---- Table Styling ---- */
    .dataframe-container {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* ---- Animations ---- */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.6; }
    }
    .pulse { animation: pulse 2s infinite; }

    /* ---- Hide Streamlit defaults (keep header for sidebar toggle!) ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* ---- Model Comparison Cards ---- */
    .model-card {
        background: linear-gradient(145deg, #1e1e2f 0%, #2a2a40 100%);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .model-card:hover {
        border-color: rgba(99,102,241,0.5);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.15);
    }
    .model-card h3 {
        color: #a78bfa;
        font-size: 1.1rem;
        margin: 0 0 0.8rem 0;
    }
    .model-card .metric-row {
        display: flex;
        justify-content: space-between;
        padding: 0.4rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.05);
        font-size: 0.85rem;
    }
    .model-card .metric-label {
        color: rgba(255,255,255,0.5);
    }
    .model-card .metric-value {
        color: #e2e8f0;
        font-weight: 700;
    }
    .accuracy-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-weight: 800;
        font-size: 1.3rem;
        margin-top: 0.5rem;
    }
    .accuracy-good {
        background: rgba(34,197,94,0.15);
        color: #4ade80;
        border: 1px solid rgba(34,197,94,0.3);
    }
    .accuracy-moderate {
        background: rgba(234,179,8,0.15);
        color: #facc15;
        border: 1px solid rgba(234,179,8,0.3);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING (cached)
# ============================================================

@st.cache_data(ttl=3600)
def load_data():
    """
    Load cleaned historical data and forecasts from disk.
    Cached for 1 hour to avoid re-loading on every interaction.
    """
    historical = pd.read_csv(CLEANED_DATA_PATH, parse_dates=['Date'])
    forecasts = pd.read_csv(FORECAST_PATH)
    return historical, forecasts


@st.cache_data(ttl=3600)
def load_geojson():
    """Load India state boundary GeoJSON for the map."""
    if os.path.exists(GEOJSON_PATH):
        with open(GEOJSON_PATH, 'r') as f:
            return json.load(f)
    return None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def render_kpi_card(icon, value, label):
    """Render a styled KPI metric card."""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_section_header(icon, text):
    """Render a styled section header."""
    st.markdown(f"""
    <div class="section-header">
        <span>{icon}</span> {text}
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# STATE COORDINATES FOR MAP
# ============================================================
STATE_COORDS = {
    "Andhra Pradesh": [15.9129, 79.7400],
    "Arunachal Pradesh": [28.2180, 94.7278],
    "Assam": [26.2006, 92.9376],
    "Bihar": [25.0961, 85.3131],
    "Chhattisgarh": [21.2787, 81.8661],
    "Delhi": [28.7041, 77.1025],
    "Goa": [15.2993, 74.1240],
    "Gujarat": [22.2587, 71.1924],
    "Haryana": [29.0588, 76.0856],
    "Himachal Pradesh": [31.1048, 77.1734],
    "Jharkhand": [23.6102, 85.2799],
    "Karnataka": [15.3173, 75.7139],
    "Kerala": [10.8505, 76.2711],
    "Madhya Pradesh": [22.9734, 78.6569],
    "Maharashtra": [19.7515, 75.7139],
    "Manipur": [24.6637, 93.9063],
    "Meghalaya": [25.4670, 91.3662],
    "Mizoram": [23.1645, 92.9376],
    "Nagaland": [26.1584, 94.5624],
    "Odisha": [20.9517, 85.0985],
    "Punjab": [31.1471, 75.3412],
    "Puducherry": [11.9416, 79.8083],
    "Rajasthan": [27.0238, 74.2179],
    "Sikkim": [27.5330, 88.5122],
    "Tamil Nadu": [11.1271, 78.6569],
    "Telangana": [18.1124, 79.0193],
    "Tripura": [23.9408, 91.9882],
    "Uttar Pradesh": [26.8467, 80.9462],
    "Uttarakhand": [30.0668, 79.0193],
    "West Bengal": [22.9868, 87.8550],
    "Jammu and Kashmir": [33.7782, 76.5762],
    "Ladakh": [34.1526, 77.5771],
    "Chandigarh": [30.7333, 76.7794],
    "Dadra and Nagar Haveli": [20.1809, 73.0169],
    "Daman and Diu": [20.4283, 72.8397],
    "Lakshadweep": [10.5667, 72.6417],
    "Andaman and Nicobar Islands": [11.7401, 92.6586],
}


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    """Main Streamlit application entry point."""
    
    # --- Check if data files exist ---
    if not os.path.exists(CLEANED_DATA_PATH) or not os.path.exists(FORECAST_PATH):
        st.error("⚠️ Data files not found! Please run the training pipeline first:")
        st.code("python train_pipeline.py", language="bash")
        st.info("This will clean the data, train models, and generate forecasts.")
        return
    
    # --- Load data ---
    historical_df, forecast_df = load_data()
    
    # ========================================================
    # SIDEBAR
    # ========================================================
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <span style="font-size: 2.5rem;">🦠</span>
            <h2 style="color: #a78bfa; margin: 0.3rem 0; font-size: 1.2rem;">
                Outbreak Predictor
            </h2>
            <p style="color: rgba(255,255,255,0.4); font-size: 0.75rem;">
                AI-powered surveillance system
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Disease selector
        all_diseases = sorted(forecast_df['Disease'].unique().tolist())
        disease_options = ["All"] + all_diseases
        selected_disease = st.selectbox(
            "🔬 Select Disease",
            disease_options,
            index=0,
            help="Filter predictions by disease type"
        )
        
        # State filter
        all_states = sorted(historical_df['State'].unique().tolist())
        state_options = ["All States"] + all_states
        selected_state = st.selectbox(
            "📍 Select State",
            state_options,
            index=0,
            help="Filter by state for detailed view"
        )
        
        # Top-K slider
        k_value = st.slider(
            "🏆 Top K Regions",
            min_value=5,
            max_value=50,
            value=DEFAULT_TOP_K,
            step=5,
            help="Number of top affected regions to display"
        )
        
        # Forecast window
        forecast_window = st.radio(
            "📅 Forecast Window",
            ["2 Weeks", "3 Weeks"],
            index=1,
            help="How many weeks ahead to forecast"
        )
        forecast_weeks = 2 if forecast_window == "2 Weeks" else 3
        
        st.markdown("---")
        
        # Data info
        st.markdown(f"""
        <div style="background: rgba(99,102,241,0.1); border-radius: 10px; padding: 1rem; font-size: 0.8rem;">
            <p style="color: rgba(255,255,255,0.6); margin: 0;">
                📊 <strong style="color: #a78bfa;">{len(historical_df):,}</strong> historical records<br>
                🔮 <strong style="color: #a78bfa;">{len(forecast_df):,}</strong> forecast entries<br>
                🗺️ <strong style="color: #a78bfa;">{historical_df['State'].nunique()}</strong> states covered<br>
                🦠 <strong style="color: #a78bfa;">{historical_df['Disease'].nunique()}</strong> diseases tracked
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # ========================================================
    # HEADER
    # ========================================================
    st.markdown("""
    <div class="dashboard-header">
        <h1>🦠 Disease Outbreak Prediction & Surveillance</h1>
        <p>AI-powered forecasting system • IDSP Weekly Outbreak Data (2020-2025) • XGBoost + LSTM Ensemble</p>
    </div>
    """, unsafe_allow_html=True)
    
    # ========================================================
    # FILTER DATA
    # ========================================================
    # Apply disease filter to forecast
    filtered_forecast = forecast_df.copy()
    if selected_disease != "All":
        filtered_forecast = filtered_forecast[
            filtered_forecast['Disease'] == selected_disease
        ]
    
    # Apply state filter
    if selected_state != "All States":
        filtered_forecast = filtered_forecast[
            filtered_forecast['State'] == selected_state
        ]
    
    # Limit forecast columns based on window
    if forecast_weeks == 2:
        pred_cols = ['Predicted_Cases_Week1', 'Predicted_Cases_Week2']
    else:
        pred_cols = ['Predicted_Cases_Week1', 'Predicted_Cases_Week2', 'Predicted_Cases_Week3']
    
    available_pred_cols = [c for c in pred_cols if c in filtered_forecast.columns]
    
    # ========================================================
    # KPI METRICS
    # ========================================================
    total_predicted = filtered_forecast[available_pred_cols].sum().sum()
    
    # Generate alerts
    alerts_df = generate_alerts(forecast_df, historical_df)
    if selected_disease != "All":
        alerts_df = alerts_df[alerts_df['Disease'] == selected_disease]
    if selected_state != "All States":
        alerts_df = alerts_df[alerts_df['State'] == selected_state]
    
    num_high_risk = len(alerts_df)
    
    # Top disease
    if not filtered_forecast.empty:
        top_disease_series = filtered_forecast.groupby('Disease')[available_pred_cols].sum().sum(axis=1)
        top_disease = top_disease_series.idxmax() if len(top_disease_series) > 0 else "N/A"
    else:
        top_disease = "N/A"
    
    # Total forecasted deaths (estimate based on historical death rate)
    if not historical_df.empty:
        total_hist_cases = historical_df['No_of_Cases'].sum()
        total_hist_deaths = historical_df['No_of_Deaths'].sum()
        death_rate = total_hist_deaths / max(total_hist_cases, 1)
        est_deaths = int(total_predicted * death_rate)
    else:
        est_deaths = 0
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("📊", f"{int(total_predicted):,}", "Predicted Total Cases")
    with col2:
        render_kpi_card("🚨", f"{num_high_risk}", "High-Risk Alerts")
    with col3:
        render_kpi_card("🦠", top_disease[:20] if top_disease != "N/A" else "—", "Top Disease")
    with col4:
        render_kpi_card("💀", f"{est_deaths:,}", "Est. Deaths Forecast")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ========================================================
    # TWO-COLUMN LAYOUT: MAP + ALERTS
    # ========================================================
    col_map, col_alerts = st.columns([2, 1])
    
    with col_map:
        render_section_header("🗺️", "Outbreak Heatmap — State Level Risk")
        
        # Get state-level summary
        state_summary = get_state_summary(filtered_forecast, historical_df)
        
        # Create Folium map centered on India
        m = folium.Map(
            location=[22.5, 82.0],
            zoom_start=5,
            tiles='CartoDB dark_matter',
            control_scale=True,
        )
        
        # Add heatmap data points
        heat_data = []
        for _, row in state_summary.iterrows():
            state = row['State']
            cases = row['Total_Predicted_Cases']
            if state in STATE_COORDS and cases > 0:
                lat, lon = STATE_COORDS[state]
                # Weight by log of cases for better visualization
                weight = float(np.log1p(cases))
                heat_data.append([lat, lon, weight])
        
        if heat_data:
            HeatMap(
                heat_data,
                radius=30,
                blur=20,
                max_zoom=8,
                gradient={
                    0.2: '#2563eb',
                    0.4: '#7c3aed',
                    0.6: '#f59e0b',
                    0.8: '#ef4444',
                    1.0: '#dc2626',
                },
            ).add_to(m)
            
            # Add circle markers with tooltips
            for _, row in state_summary.iterrows():
                state = row['State']
                if state in STATE_COORDS:
                    lat, lon = STATE_COORDS[state]
                    cases = row['Total_Predicted_Cases']
                    radius = max(5, min(25, np.sqrt(cases) * 0.8))
                    
                    # Color based on severity
                    if cases > 100:
                        color = '#ef4444'
                    elif cases > 50:
                        color = '#f97316'
                    elif cases > 20:
                        color = '#eab308'
                    else:
                        color = '#22c55e'
                    
                    folium.CircleMarker(
                        location=[lat, lon],
                        radius=radius,
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.6,
                        popup=folium.Popup(
                            f"<b>{state}</b><br>"
                            f"Predicted Cases: {int(cases):,}<br>"
                            f"Districts: {int(row['Num_Districts_Affected'])}<br>"
                            f"Diseases: {int(row['Num_Diseases'])}",
                            max_width=200,
                        ),
                        tooltip=f"{state}: {int(cases):,} cases",
                    ).add_to(m)
        
        st_folium(m, width=None, height=450, returned_objects=[])
    
    with col_alerts:
        render_section_header("🚨", "High-Risk Alerts")
        
        if not alerts_df.empty:
            for _, alert in alerts_df.head(8).iterrows():
                level = alert.get('Alert_Level', 'HIGH')
                css_class = 'alert-critical' if level == 'CRITICAL' else 'alert-high'
                pct = alert.get('Pct_Change', 0)
                
                st.markdown(f"""
                <div class="{css_class}">
                    <strong>{'🔴' if level == 'CRITICAL' else '🟠'} {alert['State']} — {alert['District']}</strong><br>
                    {alert['Disease']} | <strong>+{pct:.0f}%</strong> surge predicted
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: rgba(34,197,94,0.1); border: 1px solid #22c55e;
                        border-radius: 10px; padding: 1.5rem; text-align: center; color: #86efac;">
                <span style="font-size: 2rem;">✅</span><br>
                <strong>No High-Risk Alerts</strong><br>
                <span style="font-size: 0.85rem;">All regions within normal parameters</span>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ========================================================
    # TIME-SERIES CHART: HISTORICAL vs FORECAST
    # ========================================================
    render_section_header("📈", "Historical Cases vs. Forecasted Trend")
    
    # Aggregate historical data by week
    hist_filtered = historical_df.copy()
    if selected_disease != "All":
        hist_filtered = hist_filtered[hist_filtered['Disease'] == selected_disease]
    if selected_state != "All States":
        hist_filtered = hist_filtered[hist_filtered['State'] == selected_state]
    
    if not hist_filtered.empty:
        weekly_cases = hist_filtered.groupby('Date').agg(
            Cases=('No_of_Cases', 'sum'),
            Deaths=('No_of_Deaths', 'sum'),
        ).reset_index()
        weekly_cases = weekly_cases.sort_values('Date')
        
        # Create forecast dates (extend from last historical date)
        last_date = weekly_cases['Date'].max()
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1),
            periods=forecast_weeks,
            freq='W-MON',
        )
        
        # Aggregate forecast by week
        forecast_values = []
        for i, col in enumerate(available_pred_cols):
            if col in filtered_forecast.columns:
                forecast_values.append(filtered_forecast[col].sum())
            else:
                forecast_values.append(0)
        
        # Build Plotly figure
        fig = go.Figure()
        
        # Historical line
        fig.add_trace(go.Scatter(
            x=weekly_cases['Date'],
            y=weekly_cases['Cases'],
            mode='lines',
            name='Historical Cases',
            line=dict(color='#6366f1', width=2),
            fill='tozeroy',
            fillcolor='rgba(99,102,241,0.1)',
        ))
        
        # Forecast line (dashed)
        # Connect from last historical point
        forecast_x = [weekly_cases['Date'].iloc[-1]] + list(forecast_dates)
        forecast_y = [weekly_cases['Cases'].iloc[-1]] + forecast_values
        
        fig.add_trace(go.Scatter(
            x=forecast_x,
            y=forecast_y,
            mode='lines+markers',
            name='Forecasted Cases',
            line=dict(color='#f59e0b', width=3, dash='dash'),
            marker=dict(size=8, color='#f59e0b', symbol='diamond'),
        ))
        
        # Confidence band (±20% around forecast)
        upper = [v * 1.2 for v in forecast_y]
        lower = [v * 0.8 for v in forecast_y]
        
        fig.add_trace(go.Scatter(
            x=forecast_x + forecast_x[::-1],
            y=upper + lower[::-1],
            fill='toself',
            fillcolor='rgba(245,158,11,0.1)',
            line=dict(color='rgba(0,0,0,0)'),
            showlegend=False,
            name='Confidence Band',
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(size=11),
            ),
            xaxis=dict(
                gridcolor='rgba(255,255,255,0.05)',
                showgrid=True,
            ),
            yaxis=dict(
                title="Number of Cases",
                gridcolor='rgba(255,255,255,0.05)',
                showgrid=True,
            ),
            hovermode='x unified',
        )
        
        st.plotly_chart(fig, width='stretch')
    else:
        st.info("No historical data available for the selected filters.")
    
    # ========================================================
    # MODEL PERFORMANCE COMPARISON
    # ========================================================
    render_section_header("🧪", "Model Performance Comparison")
    
    # Load metrics from JSON
    metrics_path = os.path.join(os.path.dirname(CLEANED_DATA_PATH), 'model_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        col_xgb, col_lstm, col_ensemble = st.columns(3)
        
        xgb_m = metrics.get('xgboost', {})
        lstm_m = metrics.get('lstm', {})
        data_s = metrics.get('data_stats', {})
        
        # XGBoost accuracy badge
        xgb_acc = xgb_m.get('Accuracy_Pct', 0)
        xgb_badge_class = 'accuracy-good' if xgb_acc > 70 else 'accuracy-moderate'
        
        with col_xgb:
            st.markdown(f'''
            <div class="model-card">
                <h3>XGBoost Regressor</h3>
                <div class="accuracy-badge {xgb_badge_class}">{xgb_acc:.1f}%</div>
                <p style="color: rgba(255,255,255,0.4); font-size: 0.7rem; margin: 0.3rem 0 0.8rem 0;">R2 Accuracy</p>
                <div class="metric-row">
                    <span class="metric-label">MAE</span>
                    <span class="metric-value">{xgb_m.get('MAE', 'N/A')}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">RMSE</span>
                    <span class="metric-value">{xgb_m.get('RMSE', 'N/A')}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">MAPE</span>
                    <span class="metric-value">{xgb_m.get('MAPE', 'N/A')}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">R2 Score</span>
                    <span class="metric-value">{xgb_m.get('R2', 'N/A')}</span>
                </div>
                <div class="metric-row" style="border: none;">
                    <span class="metric-label">Train / Test</span>
                    <span class="metric-value">{data_s.get('train_samples', 0):,} / {data_s.get('test_samples', 0):,}</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        # LSTM accuracy badge
        lstm_acc = lstm_m.get('Accuracy_Pct', 0)
        lstm_badge_class = 'accuracy-good' if lstm_acc > 70 else 'accuracy-moderate'
        
        with col_lstm:
            st.markdown(f'''
            <div class="model-card">
                <h3>LSTM Neural Network</h3>
                <div class="accuracy-badge {lstm_badge_class}">{lstm_acc:.1f}%</div>
                <p style="color: rgba(255,255,255,0.4); font-size: 0.7rem; margin: 0.3rem 0 0.8rem 0;">R2 Accuracy</p>
                <div class="metric-row">
                    <span class="metric-label">MAE</span>
                    <span class="metric-value">{lstm_m.get('MAE', 'N/A')}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">RMSE</span>
                    <span class="metric-value">{lstm_m.get('RMSE', 'N/A')}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">R2 Score</span>
                    <span class="metric-value">{lstm_m.get('R2', 'N/A')}</span>
                </div>
                <div class="metric-row" style="border: none;">
                    <span class="metric-label">Sequences</span>
                    <span class="metric-value">{data_s.get('lstm_train_seq', 0):,} / {data_s.get('lstm_test_seq', 0):,}</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        # Ensemble summary
        ensemble_acc = (xgb_acc + lstm_acc) / 2 if lstm_acc > 0 else xgb_acc
        ens_badge_class = 'accuracy-good' if ensemble_acc > 70 else 'accuracy-moderate'
        
        with col_ensemble:
            winner = 'XGBoost' if xgb_acc > lstm_acc else 'LSTM'
            st.markdown(f'''
            <div class="model-card" style="border-color: rgba(167,139,250,0.4);">
                <h3>Ensemble (Weighted Avg)</h3>
                <div class="accuracy-badge {ens_badge_class}">{ensemble_acc:.1f}%</div>
                <p style="color: rgba(255,255,255,0.4); font-size: 0.7rem; margin: 0.3rem 0 0.8rem 0;">Combined Accuracy</p>
                <div class="metric-row">
                    <span class="metric-label">Strategy</span>
                    <span class="metric-value">50/50 Weighted</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Best Model</span>
                    <span class="metric-value">{winner}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Features Used</span>
                    <span class="metric-value">{data_s.get('num_features', 0)}</span>
                </div>
                <div class="metric-row" style="border: none;">
                    <span class="metric-label">Training Time</span>
                    <span class="metric-value">{metrics.get('training_time', 0)}s</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- Plotly bar chart comparing metrics side by side ---
        if lstm_m:
            comparison_data = {
                'Metric': ['MAE', 'RMSE', 'R2 Score', 'Accuracy %'],
                'XGBoost': [
                    xgb_m.get('MAE', 0), xgb_m.get('RMSE', 0),
                    xgb_m.get('R2', 0), xgb_acc
                ],
                'LSTM': [
                    lstm_m.get('MAE', 0), lstm_m.get('RMSE', 0),
                    lstm_m.get('R2', 0), lstm_acc
                ],
            }
            
            fig_compare = go.Figure()
            fig_compare.add_trace(go.Bar(
                name='XGBoost',
                x=comparison_data['Metric'],
                y=comparison_data['XGBoost'],
                marker_color='#6366f1',
                text=[f"{v:.2f}" for v in comparison_data['XGBoost']],
                textposition='outside',
            ))
            fig_compare.add_trace(go.Bar(
                name='LSTM',
                x=comparison_data['Metric'],
                y=comparison_data['LSTM'],
                marker_color='#f59e0b',
                text=[f"{v:.2f}" for v in comparison_data['LSTM']],
                textposition='outside',
            ))
            
            fig_compare.update_layout(
                barmode='group',
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=320,
                margin=dict(l=20, r=20, t=30, b=20),
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11),
                ),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Value'),
            )
            
            st.plotly_chart(fig_compare, width='stretch')
    else:
        st.info("Model metrics not found. Run `python train_pipeline.py` to generate.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ========================================================
    # TOP-K TABLE + TREND CHART (side by side)
    # ========================================================
    col_table, col_trend = st.columns([1, 1])
    
    with col_table:
        render_section_header("🏆", f"Top {k_value} Most Affected Regions")
        
        top_k_df = get_top_k_regions(filtered_forecast, selected_disease, k_value)
        
        if not top_k_df.empty:
            # Style the dataframe
            display_cols = [c for c in ['Rank', 'State', 'District', 'Disease', 'Predicted_Total'] 
                          if c in top_k_df.columns]
            display_cols += [c for c in available_pred_cols if c in top_k_df.columns]
            
            styled_df = top_k_df[display_cols].copy()
            
            # Rename columns for display
            rename_map = {
                'Predicted_Total': '📊 Total',
                'Predicted_Cases_Week1': 'W+1',
                'Predicted_Cases_Week2': 'W+2',
                'Predicted_Cases_Week3': 'W+3',
            }
            styled_df = styled_df.rename(columns={k: v for k, v in rename_map.items() if k in styled_df.columns})
            
            st.dataframe(
                styled_df,
                use_container_width=True,
                height=400,
                hide_index=True,
            )
        else:
            st.info("No data available for the selected filters.")
    
    with col_trend:
        render_section_header("📊", "Trend Analysis — % Change by State")
        
        trends = get_forecast_trends(filtered_forecast, hist_filtered)
        
        if not trends.empty:
            # Aggregate at state level
            state_trends = trends.groupby('State', as_index=False).agg(
                Avg_Pct_Change=('Pct_Change', 'mean'),
                Predicted_Avg=('Predicted_Avg_Cases', 'sum'),
            )
            state_trends = state_trends.sort_values('Avg_Pct_Change', ascending=True)
            state_trends = state_trends.tail(15)  # Top 15 states
            
            # Color based on trend direction
            colors = [
                '#ef4444' if x > 50 else '#f97316' if x > 20 else
                '#eab308' if x > 0 else '#22c55e'
                for x in state_trends['Avg_Pct_Change']
            ]
            
            fig_trend = go.Figure(go.Bar(
                x=state_trends['Avg_Pct_Change'],
                y=state_trends['State'],
                orientation='h',
                marker_color=colors,
                text=[f"{x:+.1f}%" for x in state_trends['Avg_Pct_Change']],
                textposition='outside',
                textfont=dict(size=10),
            ))
            
            fig_trend.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=400,
                margin=dict(l=10, r=60, t=10, b=10),
                xaxis=dict(
                    title="% Change",
                    gridcolor='rgba(255,255,255,0.05)',
                    zeroline=True,
                    zerolinecolor='rgba(255,255,255,0.2)',
                ),
                yaxis=dict(
                    gridcolor='rgba(255,255,255,0.05)',
                ),
            )
            
            st.plotly_chart(fig_trend, width='stretch')
        else:
            st.info("Insufficient data for trend analysis.")
    
    # ========================================================
    # DISEASE DISTRIBUTION PIE CHART
    # ========================================================
    render_section_header("🧬", "Disease Distribution in Forecasts")
    
    col_pie, col_state_bar = st.columns(2)
    
    with col_pie:
        if not filtered_forecast.empty:
            disease_dist = filtered_forecast.groupby('Disease')[available_pred_cols].sum().sum(axis=1)
            disease_dist = disease_dist.sort_values(ascending=False).head(10)
            
            fig_pie = go.Figure(go.Pie(
                labels=disease_dist.index,
                values=disease_dist.values,
                hole=0.45,
                textinfo='label+percent',
                textfont=dict(size=10),
                marker=dict(
                    colors=px.colors.sequential.Viridis,
                    line=dict(color='rgba(0,0,0,0.3)', width=1),
                ),
            ))
            
            fig_pie.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=350,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=False,
            )
            
            st.plotly_chart(fig_pie, width='stretch')
    
    with col_state_bar:
        if not filtered_forecast.empty:
            state_cases = filtered_forecast.groupby('State')[available_pred_cols].sum().sum(axis=1)
            state_cases = state_cases.sort_values(ascending=False).head(10)
            
            fig_bar = go.Figure(go.Bar(
                x=state_cases.values,
                y=state_cases.index,
                orientation='h',
                marker=dict(
                    color=state_cases.values,
                    colorscale='Viridis',
                    showscale=False,
                ),
                text=[f"{int(v):,}" for v in state_cases.values],
                textposition='outside',
            ))
            
            fig_bar.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=350,
                margin=dict(l=10, r=80, t=10, b=10),
                xaxis=dict(
                    title="Predicted Cases",
                    gridcolor='rgba(255,255,255,0.05)',
                ),
                yaxis=dict(autorange='reversed'),
            )
            
            st.plotly_chart(fig_bar, width='stretch')
    
    # ========================================================
    # FOOTER
    # ========================================================
    st.markdown("""
    <br>
    <div style="text-align: center; padding: 1.5rem; 
                border-top: 1px solid rgba(255,255,255,0.1);
                color: rgba(255,255,255,0.3); font-size: 0.75rem;">
        Disease Outbreak Prediction System v1.0 • Powered by XGBoost + LSTM Ensemble •
        Data Source: IDSP Weekly Outbreaks (2020-2025)
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()
