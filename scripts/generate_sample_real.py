import pandas as pd
import numpy as np
import os

def generate_sample_data(n=100, output_path='data/real.csv', seed=42):
    np.random.seed(seed)
    
    ages = np.random.randint(18, 90, size=n)
    genders = np.random.choice(['Male', 'Female'], size=n)
    diagnoses = np.random.choice(
        ['Diabetes', 'Hypertension', 'Healthy', 'COPD'], 
        size=n, 
        p=[0.25, 0.3, 0.3, 0.15]
    )
    sbp = np.clip((ages * 0.5 + np.random.normal(110, 15, size=n)).astype(int), 90, 200)
    dbp = np.clip((sbp - np.random.randint(20, 50, size=n)), 50, 120)
    glucose = np.clip(np.random.normal(120, 40, size=n), 60, 400)
    heart_rate = np.clip(np.random.randint(55, 110, size=n), 50, 130)
    length_of_stay = np.random.randint(0, 15, size=n)
    
    df = pd.DataFrame({
        'patient_id': [f'P{i:04d}' for i in range(n)],
        'age': ages,
        'gender': genders,
        'diagnosis': diagnoses,
        'sbp': sbp,
        'dbp': dbp,
        'glucose': glucose,
        'heart_rate': heart_rate,
        'length_of_stay': length_of_stay
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {n} sample records and saved to {output_path}")
    return df

if __name__ == "__main__":
    generate_sample_data()
