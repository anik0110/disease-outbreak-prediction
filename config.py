# ============================================================
# config.py — Central Configuration & Constants
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
This module stores all constants, mappings, and hyperparameters
used across the pipeline. Centralizing config here ensures
consistency and easy tuning.
"""

import os

# ============================================================
# PATH CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "IDSP_Weekly_Outbreaks_2020_2025.csv")
CLEANED_DATA_PATH = os.path.join(BASE_DIR, "cleaned_data.csv")
FEATURED_DATA_PATH = os.path.join(BASE_DIR, "featured_data.csv")
FORECAST_PATH = os.path.join(BASE_DIR, "forecasts.csv")
XGB_MODEL_PATH = os.path.join(BASE_DIR, "xgb_model.pkl")
LSTM_MODEL_PATH = os.path.join(BASE_DIR, "lstm_model.pt")
ENCODERS_PATH = os.path.join(BASE_DIR, "encoders.pkl")
GEOJSON_PATH = os.path.join(BASE_DIR, "assets", "india_states.geojson")

# ============================================================
# IDSP STATE CODE → FULL STATE NAME MAPPING
# ============================================================
# These 2-letter codes are extracted from the Unique_ID field
# (e.g., "AS/BI/2025/14/585" → state code = "AS" = Assam)
STATE_CODE_MAP = {
    "AN": "Andaman and Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BH": "Bihar",
    "BR": "Bihar",          # alternate code seen in data
    "CH": "Chandigarh",
    "CG": "Chhattisgarh",
    "CT": "Chhattisgarh",   # alternate code
    "DL": "Delhi",
    "DD": "Daman and Diu",
    "DN": "Dadra and Nagar Haveli",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HR": "Haryana",
    "HP": "Himachal Pradesh",
    "JK": "Jammu and Kashmir",
    "JH": "Jharkhand",
    "KA": "Karnataka",
    "KN": "Karnataka",      # alternate code
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MP": "Madhya Pradesh",
    "MH": "Maharashtra",
    "MN": "Manipur",
    "ML": "Meghalaya",
    "MG": "Meghalaya",      # alternate code
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "OR": "Odisha",         # alternate code
    "PB": "Punjab",
    "PD": "Puducherry",
    "PY": "Puducherry",     # alternate code
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TN": "Tamil Nadu",
    "TS": "Telangana",
    "TG": "Telangana",      # alternate code
    "TR": "Tripura",
    "UK": "Uttarakhand",
    "UA": "Uttarakhand",    # alternate code
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# ============================================================
# KNOWN DISEASE NAMES (for regex-based extraction)
# ============================================================
# Ordered from most specific to least specific to avoid
# partial matches (e.g., "Hepatitis A" before "Hepatitis")
KNOWN_DISEASES = [
    "Acute Diarrheal Disease",
    "Diarrheal Disease",
    "Acute Encephalitis Syndrome",
    "Hepatitis A",
    "Hepatitis B",
    "Hepatitis C",
    "Hepatitis E",
    "Hepatitis",
    "Japanese Encephalitis",
    "Food Poisoning",
    "Suspected Food Poisoning",
    "Dengue",
    "Dengue Fever",
    "Malaria",
    "Cholera",
    "Typhoid",
    "Suspected Typhoid",
    "Chickenpox",
    "Measles",
    "Mumps",
    "Leptospirosis",
    "Rabies",
    "Chikungunya",
    "Scrub Typhus",
    "Diphtheria",
    "Pertussis",
    "Influenza",
    "Fever with Rash",
    "Fever",
    "Acute Respiratory Infection",
    "Pneumonia",
    "Meningitis",
    "Mushroom Poisoning",
    "Snake Bite",
    "Anthrax",
    "Brucellosis",
    "Kyasanur Forest Disease",
    "Crimean-Congo Haemorrhagic Fever",
]

# ============================================================
# MODEL HYPERPARAMETERS
# ============================================================

# --- XGBoost ---
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

# --- LSTM / GRU ---
LSTM_PARAMS = {
    "input_size": 10,       # Will be set dynamically based on features
    "hidden_size": 128,     # Increased from 64 for more capacity
    "num_layers": 3,        # Increased from 2 for deeper representation
    "dropout": 0.15,        # Slightly reduced dropout
    "output_size": 3,       # Predict next 3 weeks
    "sequence_length": 12,  # Increased from 8 — use more history
    "batch_size": 64,       # Increased for GPU throughput
    "epochs": 100,          # Increased from 20 for full convergence
    "learning_rate": 0.001,
}

# --- Ensemble ---
ENSEMBLE_WEIGHTS = {
    "xgboost": 0.70,   # XGBoost has 83.8% R2 — dominant model
    "lstm": 0.30,       # LSTM captures temporal patterns as supplement
}

# --- General ---
FORECAST_HORIZON = 3       # Predict 3 weeks ahead
TRAIN_TEST_SPLIT = 0.85    # 85% train, 15% test
DEFAULT_TOP_K = 10          # Default number of top regions
ALERT_THRESHOLD = 1.5       # 50% surge = high risk alert
