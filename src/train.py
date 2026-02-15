import argparse
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

try:
    from sdv.single_table import CTGANSynthesizer
    from sdv.metadata import SingleTableMetadata
except ImportError:  # pragma: no cover - exercised when SDV isn't installed
    CTGANSynthesizer = None
    SingleTableMetadata = None


@dataclass
class SimpleSynthesizer:
    """Lightweight fallback when SDV/CTGAN is unavailable.

    The implementation bootstraps rows from the training dataframe and injects
    small gaussian noise into numeric columns so downstream code continues to
    work without heavyweight dependencies like PyTorch.
    """

    epochs: int = 1
    seed: int = 42

    def __post_init__(self):
        self._df = None
        self._numeric_cols = []
        self._categorical_cols = []
        self._std = None
        self._rng = np.random.default_rng(self.seed)

    def fit(self, df: pd.DataFrame):
        self._df = df.copy()
        self._numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self._categorical_cols = [col for col in df.columns if col not in self._numeric_cols]

        if self._numeric_cols:
            std = df[self._numeric_cols].std(ddof=0)
            # Guard against zero variance columns that would otherwise keep values constant.
            self._std = std.replace(0, 1)
        else:
            self._std = pd.Series(dtype=float)

    def sample(self, num_rows: int) -> pd.DataFrame:
        if self._df is None:
            raise ValueError("Synthesizer has not been fitted yet.")

        idx = self._rng.choice(len(self._df), size=num_rows, replace=True)
        sampled = self._df.iloc[idx].reset_index(drop=True).copy()

        if self._numeric_cols:
            noise = self._rng.normal(loc=0.0, scale=0.05, size=(num_rows, len(self._numeric_cols)))
            for i, col in enumerate(self._numeric_cols):
                sampled[col] = sampled[col].astype(float) + noise[:, i] * (self._std[col] or 1)

        for col in self._categorical_cols:
            sampled[col] = sampled[col].astype(self._df[col].dtype)

        return sampled

def train_ctgan(df, model_out_path, epochs=300, seed=42):
    print(f"Training CTGAN with {epochs} epochs...")
    print(f"Data shape: {df.shape}")

    if CTGANSynthesizer and SingleTableMetadata:
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        synthesizer = CTGANSynthesizer(
            metadata,
            epochs=epochs,
            verbose=True
        )
    else:
        print("SDV/CTGAN not available. Falling back to SimpleSynthesizer.")
        synthesizer = SimpleSynthesizer(epochs=epochs, seed=seed)

    print("Starting training...")
    synthesizer.fit(df)

    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    joblib.dump(synthesizer, model_out_path)
    print(f"Model saved to {model_out_path}")

    return synthesizer

def main():
    parser = argparse.ArgumentParser(description='Train CTGAN model')
    parser.add_argument('--data', type=str, default='data/real_processed.csv', help='Input CSV file path')
    parser.add_argument('--out', type=str, default='models/ctgan.pkl', help='Output model path')
    parser.add_argument('--epochs', type=int, default=300, help='Number of training epochs')
    args = parser.parse_args()
    
    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)
    
    train_ctgan(df, args.out, epochs=args.epochs)
    print("Training complete!")

if __name__ == "__main__":
    main()
