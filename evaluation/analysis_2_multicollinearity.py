"""
Analysis 2: Feature-to-Sample Ratio and Multicollinearity Analysis
===========================================================================
Performs VIF, correlation analysis, and identifies time-dominated feature set.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import os

print("="*70)
print("ANALYSIS 2: MULTICOLLINEARITY & FEATURE RATIO ANALYSIS")
print("="*70)

# Configuration (config.py; overridable via CC_* environment variables)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from config import settings, results_dir, load_clean_features, is_time_feature
OUT = results_dir()

FEATURES_PATH = settings.path("CC_FEATURES_PATH")
TARGET_COLUMN = settings.str("CC_TARGET_COLUMN")

# Load data
_X, _y, LEAKAGE_AUDIT = load_clean_features(FEATURES_PATH)
df = pd.concat([_X, _y.rename(TARGET_COLUMN)], axis=1)

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

print(f"\nSamples: {len(X)}")
print(f"Features: {X.shape[1]}")
print(f"Feature-to-sample ratio: 1 : {len(X)/X.shape[1]:.1f}")

# Classify features as time-based or physical
# Time-derived columns: CC_TIME_KEYWORDS plus rolling/trend/delta proxies (config.REQUIRED_TIME_KEYWORDS).
time_features = [c for c in X.columns if is_time_feature(c)]
physical_features = [c for c in X.columns if c not in time_features]

print(f"\nTime-based features  : {len(time_features)}")
print(f"Physical features    : {len(physical_features)}")
print(f"\nTime features: {time_features}")
print(f"\nPhysical features: {physical_features}")

# Correlation matrix
print("\n" + "="*60)
print("CORRELATION ANALYSIS")
print("="*60)

corr_matrix = X.corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# High-correlation pairs
threshold = 0.95
high_corr_pairs = [(col, row, upper_tri.loc[row, col])
                   for col in upper_tri.columns
                   for row in upper_tri.index
                   if upper_tri.loc[row, col] > threshold]

high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
print(f"\nFeature pairs with |correlation| > {threshold}: {len(high_corr_pairs)}")
for f1, f2, c in high_corr_pairs[:20]:
    print(f"  {f1:40s} ↔ {f2:40s}: r={c:.4f}")

# Count features with at least one highly correlated partner
redundant_features = set()
for f1, f2, _ in high_corr_pairs:
    redundant_features.add(f1)
    redundant_features.add(f2)
print(f"\nFeatures involved in at least one pair with r>{threshold}: {len(redundant_features)}/{len(X.columns)}")

# VIF (Variance Inflation Factor)
print("\n" + "="*60)
print("VARIANCE INFLATION FACTOR (VIF)")
print("VIF > 10 indicates severe multicollinearity")
print("="*60)

from numpy.linalg import lstsq

def compute_vif(X_df):
    """Compute VIF for each feature using OLS R²."""
    vif_data = []
    X_arr = StandardScaler().fit_transform(X_df)
    for i, col in enumerate(X_df.columns):
        y_col = X_arr[:, i]
        X_rest = np.delete(X_arr, i, axis=1)
        coeffs, _, _, _ = lstsq(X_rest, y_col, rcond=None)
        y_pred = X_rest @ coeffs
        ss_res = np.sum((y_col - y_pred)**2)
        ss_tot = np.sum((y_col - y_col.mean())**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        # Treat numerically perfect fits as exact collinearity (avoids 1e12-scale artefacts).
        vif = np.inf if r2 >= 1.0 - 1e-12 else 1.0 / (1.0 - r2)
        vif_data.append({'feature': col, 'VIF': vif})
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

try:
    vif_df = compute_vif(X)
    print(f"\nTop 20 features by VIF:")
    for _, row in vif_df.head(20).iterrows():
        flag = "SEVERE" if row.VIF > 100 else ("HIGH" if row.VIF > 10 else "OK")
        print(f"  [{flag}] {row.feature:45s}: VIF={row.VIF:.1f}")

    severe_vif = vif_df[vif_df.VIF > 100]
    high_vif = vif_df[(vif_df.VIF > 10) & (vif_df.VIF <= 100)]
    print(f"\n  VIF > 100 (severe): {len(severe_vif)} features")
    print(f"  VIF 10-100 (high) : {len(high_vif)} features")
    print(f"  VIF <= 10 (ok)    : {len(vif_df[vif_df.VIF <= 10])} features")
    vif_df.to_csv(str(OUT / '2_vif_analysis.csv'), index=False)
except (np.linalg.LinAlgError, ValueError) as e:
    print(f"VIF computation failed: {e}", file=_sys.stderr)
    vif_df = pd.DataFrame()

# Target correlation with time vs physical features
print("\n" + "="*60)
print("FEATURE-TARGET CORRELATION (time features vs physical features)")
print("="*60)

target_corr = X.corrwith(y).abs().sort_values(ascending=False)
print("\nTop 10 features most correlated with target (deg_prmap):")
for feat, corr in target_corr.head(10).items():
    ftype = "TIME" if feat in time_features else "PHYS"
    print(f"  [{ftype}] {feat:45s}: r={corr:.4f}")

time_feat_corr = target_corr[[f for f in time_features if f in target_corr.index]]
phys_feat_corr = target_corr[[f for f in physical_features if f in target_corr.index]]

print(f"\n  Average |corr| with target:")
print(f"    Time features    : {time_feat_corr.mean():.4f}")
print(f"    Physical features: {phys_feat_corr.mean():.4f}")

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Plot 1: Correlation heatmap (top 20 features by target correlation)
ax = axes[0]
top20 = target_corr.head(20).index.tolist()
corr_sub = df[top20 + [TARGET_COLUMN]].corr()
mask = np.triu(np.ones_like(corr_sub, dtype=bool))
sns.heatmap(corr_sub, mask=mask, ax=ax, cmap='coolwarm', center=0,
            vmin=-1, vmax=1, annot=False, fmt='.2f',
            xticklabels=True, yticklabels=True)
ax.set_title('Correlation Heatmap\n(Top 20 features by target correlation)')
ax.tick_params(axis='x', rotation=90, labelsize=6)
ax.tick_params(axis='y', labelsize=6)

# Plot 2: VIF distribution
ax = axes[1]
if not vif_df.empty:
    vif_plot = vif_df.copy()
    vif_plot['VIF_capped'] = vif_plot['VIF'].replace(np.inf, 1000).clip(upper=1000)
    colors_vif = ['red' if v > 100 else ('orange' if v > 10 else 'steelblue')
                  for v in vif_plot['VIF']]
    ax.barh(range(len(vif_plot)), vif_plot['VIF_capped'].values, color=colors_vif)
    ax.set_yticks(range(len(vif_plot)))
    ax.set_yticklabels(vif_plot['feature'].values, fontsize=5)
    ax.axvline(10, color='orange', ls='--', lw=1.5, label='VIF=10')
    ax.axvline(100, color='red', ls='--', lw=1.5, label='VIF=100')
    ax.set_xlabel('VIF (capped at 1000; infinite shown at cap)')
    ax.set_title('Variance Inflation Factor\nAll Features')
    ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Plot 3: Time vs Physical feature type distribution
ax = axes[2]
type_counts = {'Time-based\nfeatures': len(time_features),
               'Physical\nfeatures': len(physical_features)}
ax.bar(type_counts.keys(), type_counts.values(),
       color=['tomato', 'steelblue'], alpha=0.8, edgecolor='black')
for k, v in type_counts.items():
    ax.text(list(type_counts.keys()).index(k), v + 0.3, str(v),
            ha='center', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Features')
ax.set_title(f'Feature Composition\n(Total: {len(X.columns)} features, {len(X)} samples)')
ax.grid(True, alpha=0.3, axis='y')

# Annotate mean correlations
ax.text(0, type_counts['Time-based\nfeatures'] * 0.6,
        f'avg |r|={time_feat_corr.mean():.3f}', ha='center', fontsize=9, color='darkred')
ax.text(1, type_counts['Physical\nfeatures'] * 0.6 + 1,
        f'avg |r|={phys_feat_corr.mean():.3f}', ha='center', fontsize=9, color='darkblue')

plt.tight_layout()
plt.savefig(str(OUT / '2_multicollinearity_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

print(f"\n\nSUMMARY:")
print(f"  - {len(time_features)}/{len(X.columns)} features are time-based")
print(f"  - {len(high_corr_pairs)} feature pairs have |r| > {threshold} (severe multicollinearity)")
print(f"  - Time features have avg correlation {time_feat_corr.mean():.3f} with target vs {phys_feat_corr.mean():.3f} for physical")
print(f"\nOutputs written to {OUT}")
