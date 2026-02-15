import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import load_and_preprocess

def test_load_and_preprocess_drops_patient_id():
    test_df = pd.DataFrame({
        'patient_id': ['P001', 'P002', 'P003'],
        'age': [45, 67, 23],
        'gender': ['Male', 'Female', 'Male']
    })
    
    test_path = '/tmp/test_data.csv'
    test_df.to_csv(test_path, index=False)
    
    result = load_and_preprocess(test_path, drop_patient_id=True)
    
    assert 'patient_id' not in result.columns
    assert 'age' in result.columns
    assert 'gender' in result.columns

def test_load_and_preprocess_handles_missing_values():
    test_df = pd.DataFrame({
        'age': [45, np.nan, 67, 23],
        'sbp': [120, 130, np.nan, 110],
        'gender': ['Male', None, 'Female', 'Male']
    })
    
    test_path = '/tmp/test_missing.csv'
    test_df.to_csv(test_path, index=False)
    
    result = load_and_preprocess(test_path, drop_patient_id=False)
    
    numeric_na = result.select_dtypes(include=[np.number]).isnull().sum().sum()
    assert numeric_na == 0, "Numeric columns should have no missing values"

def test_load_and_preprocess_clips_outliers():
    test_df = pd.DataFrame({
        'age': [150, 45, -10, 67],
        'sbp': [300, 120, 50, 140],
        'glucose': [1000, 100, -50, 120]
    })
    
    test_path = '/tmp/test_outliers.csv'
    test_df.to_csv(test_path, index=False)
    
    result = load_and_preprocess(test_path, drop_patient_id=False)
    
    assert result['age'].max() <= 120
    assert result['age'].min() >= 0
    assert result['sbp'].max() <= 250
    assert result['sbp'].min() >= 80
    assert result['glucose'].max() <= 500
    assert result['glucose'].min() >= 50

def test_load_and_preprocess_preserves_structure():
    test_df = pd.DataFrame({
        'patient_id': ['P001', 'P002'],
        'age': [45, 67],
        'gender': ['Male', 'Female'],
        'sbp': [120, 140]
    })
    
    test_path = '/tmp/test_structure.csv'
    test_df.to_csv(test_path, index=False)
    
    result = load_and_preprocess(test_path, drop_patient_id=True)
    
    assert len(result) == len(test_df)
    assert len(result.columns) == len(test_df.columns) - 1
