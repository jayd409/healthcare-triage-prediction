import pandas as pd
import numpy as np

def load_data():
    """Return the simulated emergency-department dataset.

    Patients are generated with a fixed seed using published Emergency Severity
    Index (ESI) level proportions, so every run produces the same data.
    """
    df = generate_synthetic_data()
    return df

def generate_synthetic_data():
    """Generate realistic patient triage data based on ESI (Emergency Severity Index) levels."""
    rng = np.random.default_rng(seed=42)
    n = 5000

    # Real ESI level distributions: Level 1: ~2%, Level 2: ~15%, Level 3: ~42%, Level 4: ~30%, Level 5: ~11%
    esi_dist = rng.choice([1, 2, 3, 4, 5], n, p=[0.02, 0.15, 0.42, 0.30, 0.11])

    # Real-world chief complaints in ERs
    chief_complaints = ['Chest Pain', 'Shortness of Breath', 'Abdominal Pain', 'Headache',
                       'Laceration', 'Fracture', 'Fever', 'Dizziness', 'Back Pain', 'Nausea']
    chief_complaint = rng.choice(chief_complaints, n)

    # Realistic vitals based on ESI level
    age = rng.integers(18, 96, n)
    gender = rng.choice([0, 1], n, p=[0.48, 0.52])

    # Heart rate by ESI level
    heart_rate = np.zeros(n)
    heart_rate[esi_dist == 1] = rng.integers(40, 60, (esi_dist == 1).sum())
    heart_rate[esi_dist == 2] = rng.integers(50, 80, (esi_dist == 2).sum())
    heart_rate[esi_dist == 3] = rng.normal(75, 12, (esi_dist == 3).sum())
    heart_rate[esi_dist == 4] = rng.normal(72, 10, (esi_dist == 4).sum())
    heart_rate[esi_dist == 5] = rng.normal(70, 8, (esi_dist == 5).sum())
    heart_rate = np.clip(heart_rate, 40, 180).astype(int)

    # Systolic BP by ESI level
    systolic_bp = np.zeros(n)
    systolic_bp[esi_dist == 1] = rng.integers(70, 100, (esi_dist == 1).sum())
    systolic_bp[esi_dist == 2] = rng.normal(125, 18, (esi_dist == 2).sum())
    systolic_bp[esi_dist == 3] = rng.normal(120, 14, (esi_dist == 3).sum())
    systolic_bp[esi_dist == 4] = rng.normal(118, 12, (esi_dist == 4).sum())
    systolic_bp[esi_dist == 5] = rng.normal(115, 10, (esi_dist == 5).sum())
    systolic_bp = np.clip(systolic_bp, 70, 200).astype(int)

    # Diastolic BP (realistic proportion: ~60% of systolic)
    diastolic_bp = (systolic_bp * 0.55 + rng.normal(0, 5, n)).astype(int)
    diastolic_bp = np.clip(diastolic_bp, 40, 130)

    # O2 saturation by ESI level
    spo2 = np.zeros(n)
    spo2[esi_dist == 1] = rng.normal(92, 3, (esi_dist == 1).sum())
    spo2[esi_dist == 2] = rng.normal(94, 2, (esi_dist == 2).sum())
    spo2[esi_dist == 3] = rng.normal(96, 1.5, (esi_dist == 3).sum())
    spo2[esi_dist == 4] = rng.normal(97, 1, (esi_dist == 4).sum())
    spo2[esi_dist == 5] = rng.normal(98, 1, (esi_dist == 5).sum())
    spo2 = np.clip(spo2, 85, 100)

    # Temperature (Fahrenheit)
    temp_f = rng.normal(98.6, 1.2, n)
    # Higher fever in more serious cases
    temp_f[esi_dist <= 2] = rng.normal(100.5, 1.5, (esi_dist <= 2).sum())
    temp_f = np.clip(temp_f, 96, 106)

    # Pain scale by ESI and chief complaint
    pain_scale = np.zeros(n)
    pain_scale[esi_dist == 1] = rng.integers(0, 3, (esi_dist == 1).sum())
    pain_scale[esi_dist == 2] = rng.integers(7, 11, (esi_dist == 2).sum())
    pain_scale[esi_dist == 3] = rng.integers(5, 9, (esi_dist == 3).sum())
    pain_scale[esi_dist == 4] = rng.integers(3, 7, (esi_dist == 4).sum())
    pain_scale[esi_dist == 5] = rng.integers(0, 4, (esi_dist == 5).sum())
    pain_scale = np.clip(pain_scale, 0, 10).astype(int)

    # Consciousness level by ESI
    consciousness = np.array(['alert'] * n)
    consciousness[esi_dist == 1] = rng.choice(['unresponsive', 'pain'], (esi_dist == 1).sum())
    consciousness[esi_dist == 2] = rng.choice(['pain', 'verbal', 'alert'], (esi_dist == 2).sum(), p=[0.5, 0.3, 0.2])
    consciousness[esi_dist == 3] = rng.choice(['verbal', 'alert'], (esi_dist == 3).sum(), p=[0.3, 0.7])

    # Arrival mode by ESI
    arrival_mode = rng.choice(['walk-in', 'ambulance', 'helicopter'], n, p=[0.55, 0.40, 0.05])
    arrival_mode[esi_dist == 1] = rng.choice(['ambulance', 'helicopter'], (esi_dist == 1).sum(), p=[0.7, 0.3])
    arrival_mode[esi_dist == 2] = rng.choice(['walk-in', 'ambulance'], (esi_dist == 2).sum(), p=[0.3, 0.7])

    prev_visits = rng.integers(0, 11, n)
    num_comorbidities = rng.integers(0, 6, n)
    num_comorbidities[age > 65] = rng.integers(1, 5, (age > 65).sum())

    age_group = pd.cut(age, bins=[0, 30, 50, 65, 80, 100], labels=['18-30', '31-50', '51-65', '66-80', '80+'])

    df = pd.DataFrame({
        'age': age, 'gender': gender, 'chief_complaint': chief_complaint,
        'systolic_bp': systolic_bp, 'diastolic_bp': diastolic_bp, 'heart_rate': heart_rate,
        'spo2': spo2, 'temp_f': temp_f, 'pain_scale': pain_scale, 'consciousness': consciousness,
        'arrival_mode': arrival_mode, 'prev_visits': prev_visits, 'num_comorbidities': num_comorbidities,
        'age_group': age_group, 'triage_level': esi_dist
    })

    print(f"Generated realistic ESI triage data: {n} records")
    return df
