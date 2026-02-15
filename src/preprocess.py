import pandas as pd
import numpy as np
import argparse
import os

def load_and_preprocess(path, drop_patient_id=True):
    df = pd.read_csv(path)
    
    if drop_patient_id and 'patient_id' in df.columns:
        df = df.drop('patient_id', axis=1)
    
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
    
    if 'age' in df.columns:
        df['age'] = df['age'].clip(0, 120)
    if 'sbp' in df.columns:
        df['sbp'] = df['sbp'].clip(80, 250)
    if 'dbp' in df.columns:
        df['dbp'] = df['dbp'].clip(40, 150)
    if 'glucose' in df.columns:
        df['glucose'] = df['glucose'].clip(50, 500)
    if 'heart_rate' in df.columns:
        df['heart_rate'] = df['heart_rate'].clip(40, 200)
    if 'length_of_stay' in df.columns:
        df['length_of_stay'] = df['length_of_stay'].clip(0, 365)
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Preprocess healthcare data')
    parser.add_argument('--input', type=str, default='data/real.csv', help='Input CSV file path')
    parser.add_argument('--output', type=str, default='data/real_processed.csv', help='Output CSV file path')
    args = parser.parse_args()
    
    print(f"Loading data from {args.input}...")
    df = load_and_preprocess(args.input)
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Preprocessed data saved to {args.output}")
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")

if __name__ == "__main__":
    main()
