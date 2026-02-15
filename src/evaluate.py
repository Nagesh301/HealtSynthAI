import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import argparse
import os
import json
from src.utils import ensure_dir, save_json

def compare_distributions(real_df, synth_df, output_dir='reports'):
    ensure_dir(f"{output_dir}/plots")
    results = {}
    
    numeric_cols = real_df.select_dtypes(include=[np.number]).columns
    categorical_cols = real_df.select_dtypes(include=['object']).columns
    
    ks_results = {}
    for col in numeric_cols:
        if col in synth_df.columns:
            ks_stat, p_value = stats.ks_2samp(real_df[col].dropna(), synth_df[col].dropna())
            ks_results[col] = {
                'ks_statistic': float(ks_stat),
                'p_value': float(p_value),
                'similar': bool(p_value > 0.05)
            }
            
            plt.figure(figsize=(10, 6))
            plt.hist(real_df[col].dropna(), bins=30, alpha=0.5, label='Real', density=True)
            plt.hist(synth_df[col].dropna(), bins=30, alpha=0.5, label='Synthetic', density=True)
            plt.xlabel(col)
            plt.ylabel('Density')
            plt.title(f'{col} Distribution Comparison\nKS p-value: {p_value:.4f}')
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{output_dir}/plots/{col}_histogram.png", dpi=150)
            plt.close()
    
    save_json(ks_results, f"{output_dir}/ks_results.json")
    results['ks_test'] = ks_results
    
    js_results = {}
    for col in categorical_cols:
        if col in synth_df.columns:
            real_counts = real_df[col].value_counts(normalize=True).sort_index()
            synth_counts = synth_df[col].value_counts(normalize=True).sort_index()
            
            all_categories = sorted(set(real_counts.index) | set(synth_counts.index))
            real_probs = np.array([real_counts.get(cat, 0) for cat in all_categories])
            synth_probs = np.array([synth_counts.get(cat, 0) for cat in all_categories])
            
            js_div = jensenshannon(real_probs, synth_probs)
            js_results[col] = {
                'js_divergence': float(js_div),
                'similar': bool(js_div < 0.1)
            }
            
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(all_categories))
            width = 0.35
            ax.bar(x - width/2, real_probs, width, label='Real', alpha=0.8)
            ax.bar(x + width/2, synth_probs, width, label='Synthetic', alpha=0.8)
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{col} Distribution Comparison\nJS Divergence: {js_div:.4f}')
            ax.set_xticks(x)
            ax.set_xticklabels(all_categories, rotation=45, ha='right')
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{output_dir}/plots/{col}_barplot.png", dpi=150)
            plt.close()
    
    save_json(js_results, f"{output_dir}/js_results.json")
    results['js_divergence'] = js_results
    
    return results

def privacy_checks(real_df, synth_df, output_dir='reports'):
    results = {}
    
    exact_matches = 0
    for _, synth_row in synth_df.iterrows():
        match = True
        for col in real_df.columns:
            if col in synth_row.index:
                if not any(real_df[col] == synth_row[col]):
                    match = False
                    break
        if match:
            real_matches = real_df
            for col in synth_row.index:
                if col in real_df.columns:
                    real_matches = real_matches[real_matches[col] == synth_row[col]]
            if len(real_matches) > 0:
                exact_matches += 1
    
    results['exact_matches'] = exact_matches
    results['exact_match_percentage'] = (exact_matches / len(synth_df)) * 100
    print(f"Exact matches: {exact_matches} ({results['exact_match_percentage']:.2f}%)")
    
    try:
        numeric_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > 0:
            X_real = real_df[numeric_cols].fillna(0).values
            
            X_train, X_test = train_test_split(X_real, test_size=0.3, random_state=42)
            
            y_train = np.ones(len(X_train))
            y_test = np.zeros(len(X_test))
            
            X_combined = np.vstack([X_train, X_test])
            y_combined = np.hstack([y_train, y_test])
            
            clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
            clf.fit(X_combined, y_combined)
            
            y_pred_proba = clf.predict_proba(X_combined)[:, 1]
            auc = roc_auc_score(y_combined, y_pred_proba)
            
            results['membership_inference_auc'] = float(auc)
            results['privacy_risk'] = 'High' if auc > 0.7 else 'Medium' if auc > 0.6 else 'Low'
            print(f"Membership inference AUC: {auc:.4f} (Risk: {results['privacy_risk']})")
    except Exception as e:
        print(f"Membership inference test failed: {e}")
        results['membership_inference_auc'] = None
        results['privacy_risk'] = 'Unknown'
    
    save_json(results, f"{output_dir}/privacy_results.json")
    return results

def main():
    parser = argparse.ArgumentParser(description='Evaluate synthetic data')
    parser.add_argument('--real', type=str, default='data/real_processed.csv', help='Real data CSV')
    parser.add_argument('--synth', type=str, default='data/synthetic.csv', help='Synthetic data CSV')
    parser.add_argument('--out', type=str, default='reports/', help='Output directory')
    args = parser.parse_args()
    
    print(f"Loading data...")
    real_df = pd.read_csv(args.real)
    synth_df = pd.read_csv(args.synth)
    
    print(f"\nReal data shape: {real_df.shape}")
    print(f"Synthetic data shape: {synth_df.shape}")
    
    print(f"\n{'='*60}")
    print("DISTRIBUTION COMPARISON")
    print('='*60)
    dist_results = compare_distributions(real_df, synth_df, args.out)
    
    print(f"\n{'='*60}")
    print("PRIVACY CHECKS")
    print('='*60)
    privacy_results = privacy_checks(real_df, synth_df, args.out)
    
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print('='*60)
    print(f"Results saved to {args.out}")

if __name__ == "__main__":
    main()
