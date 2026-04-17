# ============================================================
# data_cleaning.py — Phase 1: Data Cleaning & Preprocessing
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
Handles the messy IDSP CSV data cleaning using regex-based
parsing. The raw CSV has garbled columns where State, District,
Disease, and narrative text bleed across fields.

Strategy:
1. Parse Unique_ID (reliable) to extract state/district codes
2. Map codes to full names via config.STATE_CODE_MAP
3. Extract disease names via regex from multiple columns
4. Clean numeric columns (No_of_Cases, No_of_Deaths)
5. Aggregate weekly by (State, District, Disease)
6. Build continuous weekly time series with zero-fill for missing weeks
"""

import re
import warnings
import pandas as pd
import numpy as np

from config import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    STATE_CODE_MAP,
    KNOWN_DISEASES,
)

warnings.filterwarnings("ignore")


# ============================================================
# NOISE / INVALID DISTRICT NAMES TO FILTER OUT
# ============================================================
NOISE_WORDS = {
    'Pradesh', 'Under', 'Surveillance', 'Control', 'Death',
    'Acute', 'Food', 'Suspected', 'Fever', 'Disease', 'Cases',
    'Deaths', 'Status', 'Outbreak', 'Start', 'Comments', 'Action',
    'Taken', 'Reporting', 'Current', 'Date', 'Rash', 'Diarrheal',
    'Poisoning', 'Hepatitis', 'Measles', 'Typhoid', 'Chickenpox',
    'Dengue', 'Malaria', 'Cholera', 'Mumps', 'Rabies', 'No',
    'Of', 'The', 'And', 'For', 'From', 'With', 'Was', 'Were',
    'Are', 'All', 'Out', 'Which', 'By', 'On', 'To', 'In', 'At',
    'Positive', 'Negative', 'Samples', 'Sent', 'Collected',
    'Investigation', 'Investigated', 'Community', 'Health',
    'Education', 'Given', 'Peripheral', 'Team', 'Hygiene',
    'Sanitation', 'Awareness', 'IEC', 'District', 'RRT',
    'IgM', 'ELISA', 'DPHL', 'PHC', 'CHC', 'SC',
    'Pa', 'Page', 'Virus', 'Zoster', 'IgG', 'Culture',
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def parse_unique_id(uid):
    """
    Parse the Unique_ID field to extract structured information.
    
    Format: "SS/DDD/YYYY/WW/NNN"
    Where:
        SS   = 2-letter state code (e.g., "AS" for Assam)
        DDD  = 2-4 letter district code (e.g., "BI" for Biswanath)
        YYYY = Year
        WW   = Week number
        NNN  = Serial number
    
    Args:
        uid (str): The Unique_ID string from the raw CSV.
    
    Returns:
        dict: Parsed components or None if parsing fails.
    """
    if pd.isna(uid):
        return None
    
    pattern = r'^([A-Z]{2})/([A-Z]{2,4})/(\d{4})/(\d{1,2})/(\d+)$'
    match = re.match(pattern, str(uid).strip())
    
    if match:
        return {
            'state_code': match.group(1),
            'district_code': match.group(2),
            'year': int(match.group(3)),
            'week': int(match.group(4)),
            'serial': int(match.group(5)),
        }
    return None


def extract_disease_name(row):
    """
    Extract the disease/illness name from multiple CSV columns.
    Searches all text fields against our known disease list,
    preferring the most specific match.
    """
    text_fields = []
    for col in ['Disease_Illness', 'State_UT', 'District', 'Comments_Action_Taken']:
        if col in row.index and pd.notna(row[col]):
            text_fields.append(str(row[col]))
    
    combined_text = " ".join(text_fields)
    
    # Search known diseases (most specific first)
    for disease in KNOWN_DISEASES:
        pattern = re.escape(disease)
        if re.search(pattern, combined_text, re.IGNORECASE):
            return disease
    
    # Fallback patterns
    fallback_patterns = {
        r'diarrh': 'Diarrheal Disease',
        r'food\s*poison': 'Food Poisoning',
        r'chicken\s*pox': 'Chickenpox',
        r'fever\s*with\s*rash': 'Fever with Rash',
        r'hepatitis': 'Hepatitis',
        r'encephalitis': 'Acute Encephalitis Syndrome',
        r'dengue': 'Dengue',
        r'malaria': 'Malaria',
        r'typhoid': 'Typhoid',
        r'measles': 'Measles',
        r'mumps': 'Mumps',
        r'cholera': 'Cholera',
        r'leptospir': 'Leptospirosis',
        r'chikungun': 'Chikungunya',
        r'rabies': 'Rabies',
        r'scrub\s*typhus': 'Scrub Typhus',
        r'influenza': 'Influenza',
        r'pneumonia': 'Pneumonia',
        r'mushroom': 'Mushroom Poisoning',
    }
    
    for pattern, disease_name in fallback_patterns.items():
        if re.search(pattern, combined_text, re.IGNORECASE):
            return disease_name
    
    return "Other"


def extract_district_name(row, parsed_uid):
    """
    Extract the district name from the Comments_Action_Taken field
    (most reliable) or the State_UT column (second fallback).
    Falls back to the district code from Unique_ID.
    """
    # --- Strategy 1: Extract from Comments_Action_Taken ---
    if pd.notna(row.get('Comments_Action_Taken')):
        comments = str(row['Comments_Action_Taken'])
        # Match "District: Thrissur" or "District Thrissur"
        district_match = re.search(
            r'District[:\s]+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)',
            comments
        )
        if district_match:
            candidate = district_match.group(1).strip()
            # Verify it's not a noise word
            if candidate not in NOISE_WORDS and len(candidate) > 2:
                return candidate
    
    # --- Strategy 2: Extract from State_UT column ---
    if pd.notna(row.get('State_UT')):
        state_text = str(row['State_UT']).strip()
        
        if parsed_uid and parsed_uid['state_code'] in STATE_CODE_MAP:
            state_name = STATE_CODE_MAP[parsed_uid['state_code']]
            # Remove state name and extract next word(s)
            remaining = state_text
            # Try removing full state name or first word of state
            for variant in [state_name] + state_name.split():
                remaining = re.sub(
                    re.escape(variant), '', remaining, count=1, flags=re.IGNORECASE
                ).strip()
            
            # Get the first 1-2 clean words (before any numbers/noise)
            district_match = re.match(r'^([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)', remaining)
            if district_match:
                candidate = district_match.group(1).strip()
                # Filter out noise words
                words = candidate.split()
                clean_words = [w for w in words if w not in NOISE_WORDS]
                if clean_words:
                    return " ".join(clean_words)
    
    # --- Fallback: use district code from Unique_ID ---
    if parsed_uid:
        return parsed_uid['district_code']
    
    return "Unknown"


def extract_state_name(row, parsed_uid):
    """Extract state name from parsed Unique_ID code mapping."""
    if parsed_uid and parsed_uid['state_code'] in STATE_CODE_MAP:
        return STATE_CODE_MAP[parsed_uid['state_code']]
    
    # Fallback: try text matching
    if pd.notna(row.get('State_UT')):
        state_text = str(row['State_UT']).strip()
        known_states = set(STATE_CODE_MAP.values())
        for state in known_states:
            if state_text.lower().startswith(state.lower()):
                return state
    
    return "Unknown"


def clean_numeric(value):
    """Safely convert a value to a non-negative integer."""
    if pd.isna(value):
        return 0
    str_val = str(value).strip()
    try:
        result = int(float(str_val))
        return max(0, result)
    except (ValueError, TypeError):
        pass
    match = re.search(r'(\d+)', str_val)
    if match:
        return int(match.group(1))
    return 0


def is_valid_district(name):
    """
    Check if a district name is valid (not noise/garbled text).
    Valid districts are 2+ chars, start with uppercase, and
    don't consist entirely of noise words.
    """
    if not name or name == "Unknown":
        return False
    if len(name) < 2:
        return False
    # Check each word
    words = name.split()
    clean_words = [w for w in words if w not in NOISE_WORDS]
    if not clean_words:
        return False
    # Must start with a letter
    if not name[0].isalpha():
        return False
    # Should not be too long (garbled text tends to be long)
    if len(name) > 30:
        return False
    return True


# ============================================================
# TIME SERIES GAP-FILLING
# ============================================================

def build_continuous_timeseries(df_agg):
    """
    Convert sparse outbreak data into continuous weekly time series.
    
    The raw IDSP data is event-based: a row only exists when an
    outbreak was reported. For time-series modeling, we need
    continuous weekly data with zeros for weeks without outbreaks.
    
    Strategy: For each (State, Disease) pair, create a row for
    every week in the date range, filling missing weeks with 0 cases.
    We aggregate at State+Disease level (not district) to ensure
    enough data density for modeling.
    
    Args:
        df_agg (pd.DataFrame): Aggregated outbreak data.
    
    Returns:
        pd.DataFrame: Continuous weekly time series.
    """
    print("\n[Extra] Building continuous weekly time series...")
    
    # Aggregate to State + Disease level for denser series
    df_state = df_agg.groupby(
        ['Year', 'Week', 'Date', 'State', 'Disease'], as_index=False
    ).agg({
        'No_of_Cases': 'sum',
        'No_of_Deaths': 'sum',
        'District': lambda x: ', '.join(sorted(set(x))),  # Keep district info
    })
    df_state = df_state.rename(columns={'District': 'Districts_Affected'})
    
    # Get the full date range
    min_date = df_state['Date'].min()
    max_date = df_state['Date'].max()
    all_weeks = pd.date_range(start=min_date, end=max_date, freq='W-MON')
    
    # Get top state-disease combinations (with >= 3 reports)
    combo_counts = df_state.groupby(['State', 'Disease']).size()
    active_combos = combo_counts[combo_counts >= 3].index.tolist()
    
    print(f"  Active (State, Disease) combos with >= 3 reports: {len(active_combos)}")
    
    rows = []
    for state, disease in active_combos:
        subset = df_state[
            (df_state['State'] == state) & (df_state['Disease'] == disease)
        ].set_index('Date')
        
        for week_date in all_weeks:
            if week_date in subset.index:
                row_data = subset.loc[week_date]
                if isinstance(row_data, pd.DataFrame):
                    row_data = row_data.iloc[0]
                rows.append({
                    'Date': week_date,
                    'Year': week_date.isocalendar()[0],
                    'Week': week_date.isocalendar()[1],
                    'State': state,
                    'Disease': disease,
                    'No_of_Cases': int(row_data['No_of_Cases']),
                    'No_of_Deaths': int(row_data['No_of_Deaths']),
                })
            else:
                rows.append({
                    'Date': week_date,
                    'Year': week_date.isocalendar()[0],
                    'Week': week_date.isocalendar()[1],
                    'State': state,
                    'Disease': disease,
                    'No_of_Cases': 0,
                    'No_of_Deaths': 0,
                })
    
    df_continuous = pd.DataFrame(rows)
    df_continuous = df_continuous.sort_values(['State', 'Disease', 'Date'])
    df_continuous = df_continuous.reset_index(drop=True)
    
    print(f"  Continuous time series rows: {len(df_continuous):,}")
    print(f"  Date range: {min_date.date()} to {max_date.date()}")
    print(f"  Unique states: {df_continuous['State'].nunique()}")
    print(f"  Unique diseases: {df_continuous['Disease'].nunique()}")
    
    return df_continuous


# ============================================================
# MAIN CLEANING PIPELINE
# ============================================================

def run_cleaning_pipeline(csv_path=None):
    """
    Execute the full data cleaning pipeline.
    
    Returns TWO DataFrames:
    1. df_events — Cleaned event-level data (for the dashboard/display) 
    2. df_timeseries — Continuous weekly time series (for ML modeling)
    """
    if csv_path is None:
        csv_path = RAW_DATA_PATH
    
    print("=" * 60)
    print("PHASE 1: DATA CLEANING & PREPROCESSING")
    print("=" * 60)
    
    # --- Step 1: Load raw data ---
    print(f"\n[1/8] Loading raw data from: {csv_path}")
    df_raw = pd.read_csv(
        csv_path,
        encoding='utf-8',
        on_bad_lines='warn',
        dtype=str,
    )
    print(f"       Raw rows loaded: {len(df_raw):,}")
    
    # --- Step 2: Parse Unique_ID ---
    print("\n[2/8] Parsing Unique_ID for state/district codes...")
    df_raw['_parsed_uid'] = df_raw['Unique_ID'].apply(parse_unique_id)
    parsed_count = df_raw['_parsed_uid'].notna().sum()
    print(f"       Successfully parsed: {parsed_count:,} / {len(df_raw):,}")
    
    df = df_raw[df_raw['_parsed_uid'].notna()].copy()
    
    # --- Step 3: Extract State names ---
    print("\n[3/8] Extracting state names...")
    df['State'] = df.apply(
        lambda row: extract_state_name(row, row['_parsed_uid']),
        axis=1
    )
    
    # --- Step 4: Extract District names ---
    print("\n[4/8] Extracting district names...")
    df['District_Clean'] = df.apply(
        lambda row: extract_district_name(row, row['_parsed_uid']),
        axis=1
    )
    # Validate district names
    df['District_Clean'] = df.apply(
        lambda row: row['District_Clean'] if is_valid_district(row['District_Clean'])
                    else row['_parsed_uid']['district_code'],
        axis=1
    )
    
    # --- Step 5: Extract Disease names ---
    print("\n[5/8] Extracting disease names...")
    df['Disease'] = df.apply(extract_disease_name, axis=1)
    
    disease_counts = df['Disease'].value_counts()
    print(f"       Unique diseases found: {len(disease_counts)}")
    for disease, count in disease_counts.head(10).items():
        print(f"         - {disease}: {count}")
    
    # --- Step 6: Clean numeric columns ---
    print("\n[6/8] Cleaning numeric columns...")
    df['No_of_Cases'] = df['No_of_Cases'].apply(clean_numeric)
    df['No_of_Deaths'] = df['No_of_Deaths'].apply(clean_numeric)
    
    # Extract Year and Week from parsed UID
    df['Year'] = df['_parsed_uid'].apply(lambda x: x['year'])
    df['Week'] = df['_parsed_uid'].apply(lambda x: x['week'])
    
    # Create date column
    df['Date'] = df.apply(
        lambda row: pd.Timestamp.fromisocalendar(
            row['Year'], min(row['Week'], 52), 1
        ),
        axis=1
    )
    
    # --- Step 7: Aggregate & finalize event data ---
    print("\n[7/8] Aggregating event data...")
    df_clean = df[[
        'Year', 'Week', 'Date', 'State', 'District_Clean',
        'Disease', 'No_of_Cases', 'No_of_Deaths'
    ]].rename(columns={'District_Clean': 'District'})
    
    df_clean = df_clean[df_clean['State'] != 'Unknown']
    
    df_events = df_clean.groupby(
        ['Year', 'Week', 'Date', 'State', 'District', 'Disease'],
        as_index=False
    ).agg({
        'No_of_Cases': 'sum',
        'No_of_Deaths': 'sum',
    })
    
    df_events = df_events.sort_values(['Year', 'Week', 'State'])
    df_events = df_events.reset_index(drop=True)
    
    print(f"       Event rows: {len(df_events):,}")
    
    # --- Step 8: Build continuous time series ---
    print("\n[8/8] Building continuous time series for ML modeling...")
    df_timeseries = build_continuous_timeseries(df_events)
    
    print(f"\n{'=' * 60}")
    print(f"CLEANING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Event rows:       {len(df_events):,}")
    print(f"  Time series rows: {len(df_timeseries):,}")
    print(f"  States:           {df_events['State'].nunique()}")
    print(f"  Districts:        {df_events['District'].nunique()}")
    print(f"  Diseases:         {df_events['Disease'].nunique()}")
    print(f"  Date range:       {df_events['Date'].min()} to {df_events['Date'].max()}")
    print(f"  Total cases:      {df_events['No_of_Cases'].sum():,}")
    
    return df_events, df_timeseries


# ============================================================
# STANDALONE EXECUTION
# ============================================================
if __name__ == "__main__":
    df_events, df_ts = run_cleaning_pipeline()
    df_events.to_csv(CLEANED_DATA_PATH, index=False)
    df_ts.to_csv(CLEANED_DATA_PATH.replace('.csv', '_timeseries.csv'), index=False)
    print(f"\nEvent data saved to: {CLEANED_DATA_PATH}")
    print(f"\nSample event rows:")
    print(df_events.head(20).to_string())
