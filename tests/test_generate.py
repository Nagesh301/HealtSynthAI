import pytest
import pandas as pd
import numpy as np
import sys
import os
import joblib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train import train_ctgan
from src.generate import generate
from src.utils import postprocess_synthetic

def test_generate_returns_correct_shape():
    toy_df = pd.DataFrame({
        'age': [45, 67, 23, 56, 34],
        'gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
        'sbp': [120, 140, 110, 130, 125]
    })
    
    model_path = '/tmp/test_model.pkl'
    model = train_ctgan(toy_df, model_path, epochs=2)
    
    n_samples = 10
    output_path = '/tmp/test_synthetic.csv'
    
    result = generate(model_path, n_samples, output_path)
    
    assert len(result) == n_samples
    assert set(result.columns) == set(toy_df.columns)

def test_generate_creates_output_file():
    toy_df = pd.DataFrame({
        'age': [45, 67, 23],
        'gender': ['Male', 'Female', 'Male']
    })
    
    model_path = '/tmp/test_model2.pkl'
    model = train_ctgan(toy_df, model_path, epochs=2)
    
    output_path = '/tmp/test_synthetic2.csv'
    if os.path.exists(output_path):
        os.remove(output_path)
    
    generate(model_path, 5, output_path)
    
    assert os.path.exists(output_path)
    
    loaded = pd.read_csv(output_path)
    assert len(loaded) == 5

def test_postprocess_synthetic_rounds_integers():
    test_df = pd.DataFrame({
        'age': [45.7, 67.2, 23.9],
        'sbp': [120.3, 140.8, 110.1],
        'glucose': [100.5, 120.2, 90.9]
    })
    
    result = postprocess_synthetic(test_df)
    
    assert result['age'].dtype == int
    assert result['sbp'].dtype == int
    assert all(result['age'] == result['age'].astype(int))

def test_postprocess_synthetic_clips_values():
    test_df = pd.DataFrame({
        'age': [150, 45, -10],
        'sbp': [300, 120, 50],
        'glucose': [1000, 100, 30]
    })
    
    result = postprocess_synthetic(test_df)
    
    assert result['age'].max() == 90
    assert result['age'].min() == 18
    assert result['sbp'].max() == 200
    assert result['sbp'].min() == 90
    assert result['glucose'].max() == 400
    assert result['glucose'].min() == 60
