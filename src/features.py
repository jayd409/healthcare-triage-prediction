import pandas as pd
import numpy as np

def engineer_features(df):
    feat = df.copy()

    feat['shock_index'] = feat['heart_rate'] / (feat['systolic_bp'] + 1)
    feat['pulse_pressure'] = feat['systolic_bp'] - feat['diastolic_bp']
    feat['age_risk_score'] = (feat['age'] > 65).astype(int) * 2 + (feat['age'] > 80).astype(int)

    chief_map = {v: i for i, v in enumerate(feat['chief_complaint'].unique())}
    feat['chief_complaint_enc'] = feat['chief_complaint'].map(chief_map)

    cons_map = {v: i for i, v in enumerate(feat['consciousness'].unique())}
    feat['consciousness_enc'] = feat['consciousness'].map(cons_map)

    arr_map = {v: i for i, v in enumerate(feat['arrival_mode'].unique())}
    feat['arrival_mode_enc'] = feat['arrival_mode'].map(arr_map)

    numeric_cols = ['age', 'gender', 'systolic_bp', 'diastolic_bp', 'heart_rate', 'spo2',
                    'temp_f', 'pain_scale', 'prev_visits', 'num_comorbidities',
                    'shock_index', 'pulse_pressure', 'age_risk_score',
                    'chief_complaint_enc', 'consciousness_enc', 'arrival_mode_enc']

    X = feat[numeric_cols].copy()
    y = feat['triage_level'].values

    mu = X.mean()
    sigma = X.std()
    sigma[sigma == 0] = 1
    X_scaled = (X - mu) / sigma

    corr_with_level = X_scaled.corrwith(pd.Series(y, name='triage_level')).abs().sort_values(ascending=False)
    print("\nTop correlated features with triage level:")
    print(corr_with_level.head(10).to_string())

    return X_scaled, y, numeric_cols, corr_with_level

def get_feature_names():
    return ['age', 'gender', 'systolic_bp', 'diastolic_bp', 'heart_rate', 'spo2',
            'temp_f', 'pain_scale', 'prev_visits', 'num_comorbidities',
            'shock_index', 'pulse_pressure', 'age_risk_score',
            'chief_complaint', 'consciousness', 'arrival_mode']
