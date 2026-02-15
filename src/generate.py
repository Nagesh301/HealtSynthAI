import argparse
import os

import joblib
import pandas as pd

# Ensures SimpleSynthesizer definition is registered when models are loaded.
from src.train import SimpleSynthesizer  # noqa: F401
from src.utils import postprocess_synthetic

def generate(model_path, n_samples, out_csv):
    print(f"Loading model from {model_path}...")
    synthesizer = joblib.load(model_path)
    
    print(f"Generating {n_samples} synthetic samples...")
    synthetic_data = synthesizer.sample(num_rows=n_samples)
    
    synthetic_data = postprocess_synthetic(synthetic_data)
    
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    synthetic_data.to_csv(out_csv, index=False)
    print(f"Synthetic data saved to {out_csv}")
    print(f"Shape: {synthetic_data.shape}")
    
    return synthetic_data

def main():
    parser = argparse.ArgumentParser(description='Generate synthetic data')
    parser.add_argument('--model', type=str, default='models/ctgan.pkl', help='Model file path')
    parser.add_argument('--n', type=int, default=100, help='Number of samples to generate')
    parser.add_argument('--out', type=str, default='data/synthetic.csv', help='Output CSV file path')
    args = parser.parse_args()
    
    generate(args.model, args.n, args.out)
    print("Generation complete!")

if __name__ == "__main__":
    main()
