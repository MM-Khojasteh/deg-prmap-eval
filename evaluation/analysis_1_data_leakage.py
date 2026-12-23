"""
Analysis 1: Data Leakage Due to Random Split in a Time-Series Dataset
==============================================================================
Compares the split strategies, reports results for
both random and temporal splits, and discusses task framing (interpolation vs
forecasting).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import os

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
set_global_seed(RANDOM_STATE)
TSCV_SPLITS = settings.int("CC_TSCV_SPLITS")

print("="*70)
print("ANALYSIS 1: DATA LEAKAGE ANALYSIS")
print("Temporal Split vs Random Split vs Time-Series Cross-Validation")
print("="*70)

# Load data
_X, _y, LEAKAGE_AUDIT = load_clean_features(FEATURES_PATH)
df = pd.concat([_X, _y.rename(TARGET_COLUMN)], axis=1)

print(f"\nData shape after cleaning: {df.shape}")

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Preserve original index order (assumed to be temporal order)
print(f"Target: min={y.min():.4f}, max={y.max():.4f}, mean={y.mean():.4f}")
print(f"Time range in index: 0 to {len(y)-1}")

# Auto-correlation at lag-1 (measure of temporal dependence)
lag1_corr = y.autocorr(lag=1)
print(f"\nAuto-correlation at lag-1: {lag1_corr:.4f}  (>0.9 = strong temporal dependence)")

models = {
    'ElasticNet': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
    'Ridge': Ridge(alpha=0.1),
    'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RANDOM_STATE),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=RANDOM_STATE),
}

results = []

# STRATEGY A: RANDOM SPLIT  (what achieved R^2 > 0.99)
print("\n" + "="*60)
print("STRATEGY A: RANDOM SPLIT (85/15)")
print("WARNING: This constitutes data leakage for time-series data.")
print("Future samples may appear in training set.")
print("="*60)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)

# Check leakage: what fraction of test indices are preceded by training indices?
train_indices = set(y_tr.index)
test_indices = sorted(y_te.index)
leakage_count = sum(1 for i in test_indices if any(j > i for j in train_indices))
leakage_pct = leakage_count / len(test_indices) * 100
print(f"  Test samples with future training neighbors: {leakage_pct:.1f}%")

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

for name, model in models.items():
    model.fit(X_tr_s, y_tr)
    y_pred = model.predict(X_te_s)
    r2 = r2_score(y_te, y_pred)
    mae = mean_absolute_error(y_te, y_pred)
    results.append({'Strategy': 'A_Random_Split', 'Model': name, 'R2': r2, 'MAE': mae})
    print(f"  {name:20s}: R^2={r2:+.4f}  MAE={mae:.4f}")

# STRATEGY B: TEMPORAL SPLIT  (train on first 85%, test on last 15%)
print("\n" + "="*60)
print("STRATEGY B: TEMPORAL SPLIT (85/15)")
print("Proper evaluation for forecasting / future prediction")
print("="*60)

split_idx = int((1.0 - TEST_SIZE) * len(X))
X_tr_t, X_te_t = X.iloc[:split_idx], X.iloc[split_idx:]
y_tr_t, y_te_t = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"  Train period: samples 0–{split_idx-1}  (mean target={y_tr_t.mean():.4f})")
print(f"  Test period:  samples {split_idx}–{len(X)-1} (mean target={y_te_t.mean():.4f})")
print(f"  Distribution shift (delta_mean): {abs(y_te_t.mean()-y_tr_t.mean()):.4f}")

scaler_t = StandardScaler()
X_tr_ts = scaler_t.fit_transform(X_tr_t)
X_te_ts = scaler_t.transform(X_te_t)

for name, model in models.items():
    m = model.__class__(**model.get_params())
    m.fit(X_tr_ts, y_tr_t)
    y_pred = m.predict(X_te_ts)
    r2 = r2_score(y_te_t, y_pred)
    mae = mean_absolute_error(y_te_t, y_pred)
    results.append({'Strategy': 'B_Temporal_Split', 'Model': name, 'R2': r2, 'MAE': mae})
    flag = "OK" if r2 > 0 else "NEGATIVE"
    print(f"  [{flag}] {name:20s}: R^2={r2:+.4f}  MAE={mae:.4f}")

# STRATEGY C: TIME-SERIES CROSS-VALIDATION (5-fold expanding window)
print("\n" + "="*60)
print("STRATEGY C: TIME-SERIES CROSS-VALIDATION (5-fold expanding window)")
print("Realistic assessment without data leakage")
print("="*60)

tscv = TimeSeriesSplit(n_splits=TSCV_SPLITS)
X_arr = X.values
y_arr = y.values

for name, model in models.items():
    fold_r2, fold_mae = [], []
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X_arr)):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_arr[tr_idx])
        Xte = sc.transform(X_arr[te_idx])
        m = model.__class__(**model.get_params())
        m.fit(Xtr, y_arr[tr_idx])
        yp = m.predict(Xte)
        fold_r2.append(r2_score(y_arr[te_idx], yp))
        fold_mae.append(mean_absolute_error(y_arr[te_idx], yp))

    mean_r2 = np.mean(fold_r2)
    std_r2 = np.std(fold_r2)
    mean_mae = np.mean(fold_mae)
    results.append({'Strategy': 'C_TSCV_5fold', 'Model': name,
                    'R2': mean_r2, 'MAE': mean_mae, 'R2_std': std_r2})
    flag = "OK" if mean_r2 > 0 else "NEGATIVE"
    print(f"  [{flag}] {name:20s}: R^2={mean_r2:+.4f}+/-{std_r2:.3f}  MAE={mean_mae:.4f}")

# STRATEGY D: MULTIPLE TEMPORAL HORIZONS  (1-step, 5-step, 10-step ahead)
print("\n" + "="*60)
print("STRATEGY D: MULTI-STEP AHEAD FORECASTING ANALYSIS")
print("How fast does performance degrade as horizon increases?")
print("="*60)

best_model = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)
horizon_results = []

for horizon in [1, 5, 10, 20, 50]:
    # Train on everything before the last `horizon+159` samples
    # Test: last 159 samples, predict `horizon` steps ahead
    test_end = len(X)
    test_start = test_end - 159
    train_end = test_start - horizon  # gap of `horizon` samples

    if train_end < 50:
        continue

    Xtr = X.iloc[:train_end]
    ytr = y.iloc[:train_end]
    Xte = X.iloc[test_start:test_end]
    yte = y.iloc[test_start:test_end]

    sc = StandardScaler()
    m = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)
    m.fit(sc.fit_transform(Xtr), ytr)
    yp = m.predict(sc.transform(Xte))
    r2 = r2_score(yte, yp)
    mae = mean_absolute_error(yte, yp)
    horizon_results.append({'horizon': horizon, 'R2': r2, 'MAE': mae})
    print(f"  Horizon {horizon:3d} steps: R^2={r2:+.4f}  MAE={mae:.4f}")

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(str(OUT / '1_data_leakage_results.csv'), index=False)
pd.DataFrame(horizon_results).to_csv(str(OUT / '1_horizon_analysis.csv'), index=False)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: R^2 by strategy
strategies = ['A_Random_Split', 'B_Temporal_Split', 'C_TSCV_5fold']
labels = ['Random Split\n(DATA LEAKAGE)', 'Temporal Split\n(Proper for forecasting)', 'TSCV 5-fold\n(Recommended)']
colors = ['tomato', 'steelblue', 'seagreen']
model_names = list(models.keys())
x = np.arange(len(model_names))
width = 0.25

ax = axes[0]
for i, (strat, label, color) in enumerate(zip(strategies, labels, colors)):
    vals = [results_df[(results_df.Strategy == strat) & (results_df.Model == m)]['R2'].values
            for m in model_names]
    vals = [v[0] if len(v) > 0 else np.nan for v in vals]
    ax.bar(x + i*width, vals, width, label=label, color=color, alpha=0.8)
ax.axhline(0, color='black', lw=0.8, ls='--')
ax.set_xticks(x + width)
ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('R^2 Score')
ax.set_title('R^2 by Split Strategy')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

# Panel 2: Target distribution train vs test (temporal split)
ax = axes[1]
ax.hist(y_tr_t, bins=30, alpha=0.6, label=f'Train (n={len(y_tr_t)})', color='steelblue')
ax.hist(y_te_t, bins=30, alpha=0.6, label=f'Test (n={len(y_te_t)})', color='tomato')
ax.set_xlabel('deg_prmap (degradation index)')
ax.set_ylabel('Count')
ax.set_title('Target Distribution: Temporal Split\n(Distribution Shift Visible)')
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 3: Horizon analysis
ax = axes[2]
if horizon_results:
    hdf = pd.DataFrame(horizon_results)
    ax.plot(hdf.horizon, hdf.R2, 'o-', color='steelblue', lw=2)
    ax.axhline(0, color='red', ls='--', lw=1)
    ax.set_xlabel('Prediction Horizon (steps ahead)')
    ax.set_ylabel('R^2 Score')
    ax.set_title('ElasticNet: R^2 vs Forecasting Horizon\n(Temporal Gap Between Train and Test)')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(OUT / '1_data_leakage_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

# Panel (b) as a standalone figure
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.linewidth': 1.2,
    'grid.alpha': 0.3,
    'patch.linewidth': 1.2,
})
fig_b, ax_b = plt.subplots(figsize=(6, 4))
ax_b.hist(y_tr_t, bins=30, alpha=0.75, label='Train', color='#1f77b4', edgecolor='white', linewidth=0.5)
ax_b.hist(y_te_t, bins=30, alpha=0.75, label='Test',  color='#ff7f0e', edgecolor='white', linewidth=0.5)
ax_b.set_xlabel('deg_prmap (degradation index)', fontsize=12, fontweight='bold')
ax_b.set_ylabel('Count', fontsize=12, fontweight='bold')
ax_b.tick_params(axis='both', labelsize=10)
for label in ax_b.get_xticklabels() + ax_b.get_yticklabels():
    label.set_fontweight('bold')
legend_b = ax_b.legend(fontsize=11, framealpha=0.9, edgecolor='gray')
for text in legend_b.get_texts():
    text.set_fontweight('bold')
ax_b.grid(True, alpha=0.3)
fig_b.tight_layout()
fig_b.savefig(str(OUT / '1_data_leakage_analysis_b.png'), dpi=150, bbox_inches='tight')
plt.close(fig_b)

# Summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)

rand_r2_mean = results_df[results_df.Strategy=='A_Random_Split']['R2'].mean()
temp_r2_mean = results_df[results_df.Strategy=='B_Temporal_Split']['R2'].mean()
tscv_r2_mean = results_df[results_df.Strategy=='C_TSCV_5fold']['R2'].mean()

print(f"\n  Random Split average R^2  : {rand_r2_mean:+.4f}  ← HIGH but LEAKY")
print(f"  Temporal Split average R^2: {temp_r2_mean:+.4f}  (forecasting setting)")
print(f"  TSCV 5-fold average R^2   : {tscv_r2_mean:+.4f}  ← Recommended eval")

print(f"\n  Auto-correlation (lag-1) = {lag1_corr:.4f}")
print(f"  → Strong temporal autocorrelation confirms data leakage risk with random split.")
print(f"\n  Task framing:")
print(f"  - Random split result (R^2≈{rand_r2_mean:.2f}) is valid ONLY for state estimation")
print(f"    (interpolation within the known operating history).")
print(f"  - For future forecasting (RUL), temporal split or TSCV is required.")
print(f"\n  Temporal split R^2={temp_r2_mean:.4f} indicates concept drift or insufficient")
print(f"  physical features.")

print("\nPlot saved: results/1_data_leakage_analysis.png")
print("CSV saved:  results/1_data_leakage_results.csv")
