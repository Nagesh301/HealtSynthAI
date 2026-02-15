import pytest
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import compare_distributions, privacy_checks

def test_compare_distributions_identical_data():
    test_df = pd.DataFrame({
        'age': [45, 67, 23, 56, 34, 78, 29, 41],
        'gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
        'sbp': [120, 140, 110, 130, 125, 135, 115, 128]
    })
    
    output_dir = '/tmp/test_eval'
    os.makedirs(output_dir, exist_ok=True)
    
    results = compare_distributions(test_df, test_df, output_dir)
    
    assert 'ks_test' in results
    assert 'js_divergence' in results
    
    for col, result in results['ks_test'].items():
        assert result['p_value'] > 0.05, f"Identical distributions should have p-value > 0.05 for {col}"

def test_compare_distributions_creates_plots():
    test_df = pd.DataFrame({
        'age': np.random.randint(20, 80, 50),
        'gender': np.random.choice(['Male', 'Female'], 50)
    })
    
    output_dir = '/tmp/test_plots'
    os.makedirs(output_dir, exist_ok=True)
    
    compare_distributions(test_df, test_df, output_dir)
    
    assert os.path.exists(f'{output_dir}/plots/age_histogram.png')
    assert os.path.exists(f'{output_dir}/plots/gender_barplot.png')

def test_privacy_checks_no_exact_matches():
    real_df = pd.DataFrame({
        'age': [45, 67, 23],
        'gender': ['Male', 'Female', 'Male'],
        'sbp': [120, 140, 110]
    })
    
    synth_df = pd.DataFrame({
        'age': [46, 68, 24],
        'gender': ['Male', 'Female', 'Male'],
        'sbp': [121, 141, 111]
    })
    
    output_dir = '/tmp/test_privacy'
    os.makedirs(output_dir, exist_ok=True)
    
    results = privacy_checks(real_df, synth_df, output_dir)
    
    assert 'exact_matches' in results
    assert results['exact_matches'] == 0

def test_privacy_checks_detects_exact_matches():
    real_df = pd.DataFrame({
        'age': [45, 67, 23],
        'gender': ['Male', 'Female', 'Male']
    })
    
    synth_df = pd.DataFrame({
        'age': [45, 68, 24],
        'gender': ['Male', 'Female', 'Male']
    })
    
    output_dir = '/tmp/test_privacy2'
    os.makedirs(output_dir, exist_ok=True)
    
    results = privacy_checks(real_df, synth_df, output_dir)
    
    assert 'exact_matches' in results
    assert 'exact_match_percentage' in results

def test_compare_distributions_handles_different_columns():
    real_df = pd.DataFrame({
        'age': [45, 67, 23],
        'gender': ['Male', 'Female', 'Male']
    })
    
    synth_df = pd.DataFrame({
        'age': [46, 68, 24],
        'gender': ['Male', 'Female', 'Male'],
        'extra_col': [1, 2, 3]
    })
    
    output_dir = '/tmp/test_diff_cols'
    os.makedirs(output_dir, exist_ok=True)
    
    results = compare_distributions(real_df, synth_df, output_dir)
    
    assert 'ks_test' in results
    assert 'age' in results['ks_test']
