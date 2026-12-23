"""
Analysis 3: Sensitivity Analysis Without Time-Based Features
======================================================================
Tests whether the model learns physical degradation or merely tracks time.
Compares: all features vs physical-only vs time-only under random and temporal splits.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error
import os

print("="*70)
print("ANALYSIS 3: SENSITIVITY ANALYSIS - TIME FEATURE REMOVAL")
print("="*70)

# Configuration (config.py; overridable via CC_* environment variables)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from config import (settings, set_global_seed, results_dir, load_clean_features,
                    time_keywords, is_time_feature, feature_groups)
OUT = results_dir()

FEATURES_PATH = settings.path("CC_FEATURES_PATH")
TARGET_COLUMN = settings.str("CC_TARGET_COLUMN")
TEST_SIZE = settings.float("CC_TEST_SIZE")
RANDOM_STATE = settings.int("CC_RANDOM_STATE")
TSCV_SPLITS = settings.int("CC_TSCV_SPLITS")
set_global_seed(RANDOM_STATE)

# Load data
_X, _y, LEAKAGE_AUDIT = load_clean_features(FEATURES_PATH)
df = pd.concat([_X, _y.rename(TARGET_COLUMN)], axis=1)

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Classify features
time_features = [c for c in X.columns if is_time_feature(c)]
physical_features = [c for c in X.columns if c not in time_features]

print(f"\nTotal features     : {len(X.columns)}")
print(f"Time features      : {len(time_features)}  {time_features}")
print(f"Physical features  : {len(physical_features)}  {physical_features}")

# Define feature sets
feature_sets = {
    f'All Features ({X.shape[1]})': X.columns.tolist(),
    'Time Features Only': time_features,
    'Physical Features Only': physical_features,
}

models = {
    'ElasticNet': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
    'Ridge': Ridge(alpha=0.1),
    'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RANDOM_STATE),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=RANDOM_STATE),
}

# Split strategies
def random_split(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)

def temporal_split(X, y):
    idx = int((1.0 - TEST_SIZE) * len(X))
    return X.iloc[:idx], X.iloc[idx:], y.iloc[:idx], y.iloc[idx:]

def tscv_eval(X_sub, y, model):
    """Mean/std of R² and mean MAE over TimeSeriesSplit folds (scaler fitted per training fold)."""
    tscv = TimeSeriesSplit(n_splits=TSCV_SPLITS)
    r2s, maes = [], []
    for tr, te in tscv.split(X_sub):
        sc = StandardScaler()
        m = model.__class__(**model.get_params())
        m.fit(sc.fit_transform(X_sub[tr]), y.values[tr])
        pred = m.predict(sc.transform(X_sub[te]))
        r2s.append(r2_score(y.values[te], pred))
        maes.append(mean_absolute_error(y.values[te], pred))
    return np.mean(r2s), np.std(r2s), np.mean(maes)

results = []

for feat_name, feat_list in feature_sets.items():
    if not feat_list:
        print(f"\nSkipping {feat_name}: no features")
        continue

    X_sub = X[feat_list].values

    print(f"\n{'='*55}")
    print(f"FEATURE SET: {feat_name}  ({len(feat_list)} features)")
    print(f"{'='*55}")

    for split_name, split_fn in [('Random Split', random_split), ('Temporal Split', temporal_split)]:
        Xtr, Xte, ytr, yte = split_fn(pd.DataFrame(X_sub, index=X.index), y)
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)

        print(f"\n  {split_name}:")
        for mname, model in models.items():
            m = model.__class__(**model.get_params())
            m.fit(Xtr_s, ytr)
            yp = m.predict(Xte_s)
            r2 = r2_score(yte, yp)
            mae = mean_absolute_error(yte, yp)
            results.append({
                'FeatureSet': feat_name,
                'SplitStrategy': split_name,
                'Model': mname,
                'R2': r2, 'MAE': mae
            })
            flag = "OK" if r2 > 0 else "NEGATIVE"
            print(f"    [{flag}] {mname:20s}: R²={r2:+.4f}  MAE={mae:.4f}")

    # TSCV
    print(f"\n  TSCV ({TSCV_SPLITS}-fold):")
    for mname, model in models.items():
        r2_mean, r2_std, mae_mean = tscv_eval(X_sub, y, model)
        results.append({
            'FeatureSet': feat_name,
            'SplitStrategy': f'TSCV {TSCV_SPLITS}-fold',
            'Model': mname,
            'R2': r2_mean, 'MAE': mae_mean
        })
        flag = "OK" if r2_mean > 0 else "NEGATIVE"
        print(f"    [{flag}] {mname:20s}: R²={r2_mean:+.4f}±{r2_std:.3f}")

results_df = pd.DataFrame(results)
results_df.to_csv(str(OUT / '3_time_sensitivity_results.csv'), index=False)

# Key finding: ElasticNet, Random Split for all three feature sets
print("\n" + "="*70)
print("KEY FINDING: ElasticNet Performance by Feature Set (Random Split)")
print("="*70)
subset = results_df[(results_df.Model == 'ElasticNet') & (results_df.SplitStrategy == 'Random Split')]
for _, row in subset.iterrows():
    print(f"  {row.FeatureSet:30s}: R²={row.R2:+.4f}")

print("\nKEY FINDING: ElasticNet Performance by Feature Set (Temporal Split)")
print("="*70)
subset = results_df[(results_df.Model == 'ElasticNet') & (results_df.SplitStrategy == 'Temporal Split')]
for _, row in subset.iterrows():
    print(f"  {row.FeatureSet:30s}: R²={row.R2:+.4f}")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
feat_names = list(feature_sets.keys())
split_names = ['Random Split', 'Temporal Split', 'TSCV 5-fold']
colors = ['steelblue', 'tomato', 'seagreen', 'orange']
model_names_plot = list(models.keys())

for ax_idx, split_name in enumerate(split_names):
    ax = axes[ax_idx]
    x = np.arange(len(feat_names))
    width = 0.2

    for m_idx, mname in enumerate(model_names_plot):
        r2_vals = []
        for fname in feat_names:
            row = results_df[(results_df.FeatureSet == fname) &
                             (results_df.SplitStrategy == split_name) &
                             (results_df.Model == mname)]
            r2_vals.append(row['R2'].values[0] if len(row) > 0 else np.nan)
        ax.bar(x + m_idx * width, r2_vals, width, label=mname,
               color=colors[m_idx], alpha=0.8)

    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([f.replace(' (50)', '').replace(' Only', '\nOnly') for f in feat_names],
                       fontsize=8)
    ax.set_ylabel('R² Score')
    ax.set_title(f'{split_name}\nR² by Feature Set')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(min(-0.1, results_df[results_df.SplitStrategy == split_name]['R2'].min() - 0.05),
                results_df[results_df.SplitStrategy == split_name]['R2'].max() + 0.05)

plt.suptitle('Sensitivity Analysis: Model Performance With vs Without Time Features\n'
             '(If "Physical Only" >> "Time Only", model learns degradation physics)', fontsize=11)
plt.tight_layout()
plt.savefig(str(OUT / '3_time_sensitivity_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

print("\n\nINTERPRETATION:")
all_r2 = results_df[(results_df.Model == 'ElasticNet') & (results_df.SplitStrategy == 'Random Split') &
                    (results_df.FeatureSet == f'All Features ({X.shape[1]})')]['R2'].values
time_r2 = results_df[(results_df.Model == 'ElasticNet') & (results_df.SplitStrategy == 'Random Split') &
                     (results_df.FeatureSet == 'Time Features Only')]['R2'].values
phys_r2 = results_df[(results_df.Model == 'ElasticNet') & (results_df.SplitStrategy == 'Random Split') &
                     (results_df.FeatureSet == 'Physical Features Only')]['R2'].values

if len(all_r2) > 0 and len(time_r2) > 0:
    time_contribution = time_r2[0] / all_r2[0] * 100 if all_r2[0] != 0 else 0
    print(f"  All features R²         : {all_r2[0]:.4f}")
    print(f"  Time features only R²   : {time_r2[0]:.4f}  ({time_contribution:.0f}% of full-model R²)")
    if len(phys_r2) > 0:
        print(f"  Physical features only R²: {phys_r2[0]:.4f}")
    if time_r2[0] > 0.8 * all_r2[0]:
        print("\n  *** CRITICAL: Time features alone explain most model performance.")
        print("      This confirms the concern: model tracks time, not physics.")
    else:
        print("\n  Physical features contribute meaningfully; time features are supplementary.")

print("\nPlot saved: results/3_time_sensitivity_analysis.png")
print("CSV saved:  results/3_time_sensitivity_results.csv")
