import os
import json
import pandas as pd
import numpy as np

def ensure_dir(directory):
    os.makedirs(directory, exist_ok=True)
    return directory

def save_json(data, filepath):
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved JSON to {filepath}")

def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

def postprocess_synthetic(df):
    df_processed = df.copy()
    
    int_cols = ['age', 'sbp', 'dbp', 'heart_rate', 'length_of_stay']
    for col in int_cols:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].round().astype(int)
    
    if 'age' in df_processed.columns:
        df_processed['age'] = df_processed['age'].clip(18, 90)
    if 'sbp' in df_processed.columns:
        df_processed['sbp'] = df_processed['sbp'].clip(90, 200)
    if 'dbp' in df_processed.columns:
        df_processed['dbp'] = df_processed['dbp'].clip(50, 120)
    if 'glucose' in df_processed.columns:
        df_processed['glucose'] = df_processed['glucose'].clip(60, 400)
    if 'heart_rate' in df_processed.columns:
        df_processed['heart_rate'] = df_processed['heart_rate'].clip(50, 130)
    if 'length_of_stay' in df_processed.columns:
        df_processed['length_of_stay'] = df_processed['length_of_stay'].clip(0, 30)
    
    return df_processed
