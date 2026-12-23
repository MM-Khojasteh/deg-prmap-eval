
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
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
TIME_ANCHOR_FEATURE = settings.str("CC_TIME_ANCHOR_FEATURE")
TEST_SIZE = settings.float("CC_TEST_SIZE")
RANDOM_STATE = settings.int("CC_RANDOM_STATE")
set_global_seed(RANDOM_STATE)
TSCV_SPLITS = settings.int("CC_TSCV_SPLITS")
S3_TRAIN_FRAC = settings.float("CC_S3_TRAIN_FRAC")
S3_VAL_FRAC = settings.float("CC_S3_VAL_FRAC")

_X, _y, LEAKAGE_AUDIT = load_clean_features(FEATURES_PATH)
df = pd.concat([_X, _y.rename(TARGET_COLUMN)], axis=1)
X_all = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Preserve the original feature order used by these strategies.
physical_columns = feature_groups(X_all.columns)["Physical_8"]
PHYS = [c for c in X_all.columns if c in physical_columns]
REDUCED = [TIME_ANCHOR_FEATURE] + PHYS

print(f"Physical features ({len(PHYS)}): {PHYS}")
print(f"Reduced features ({len(REDUCED)}): {REDUCED}")

models = {
    'Ridge': Ridge(alpha=0.1),
    'ElasticNet': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
    'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RANDOM_STATE),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=RANDOM_STATE),
}

results = []

def eval_split(X_sub, y, split_type, model):
    if split_type == 'random':
        Xtr, Xte, ytr, yte = train_test_split(X_sub, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    else:
        idx = int((1.0 - TEST_SIZE) * len(X_sub))
        Xtr, Xte, ytr, yte = X_sub.iloc[:idx], X_sub.iloc[idx:], y.iloc[:idx], y.iloc[idx:]
    sc = StandardScaler()
    m = model.__class__(**model.get_params())
    m.fit(sc.fit_transform(Xtr), ytr)
    yp = m.predict(sc.transform(Xte))
    return r2_score(yte, yp), mean_absolute_error(yte, yp)

def eval_tscv(X_sub, y, model):
    tscv = TimeSeriesSplit(n_splits=TSCV_SPLITS)
    r2s = []
    for tr, te in tscv.split(X_sub.values):
        sc = StandardScaler()
        m = model.__class__(**model.get_params())
        m.fit(sc.fit_transform(X_sub.values[tr]), y.values[tr])
        r2s.append(r2_score(y.values[te], m.predict(sc.transform(X_sub.values[te]))))
    return np.mean(r2s), np.std(r2s)

# S1: Physical features only
print("\n=== S1: Physical Features Only ===")
X_phys = X_all[PHYS]
for mname, model in models.items():
    for split_type in ['random', 'temporal']:
        r2, mae = eval_split(X_phys, y, split_type, model)
        results.append({'Script': 'S1', 'FeatureSet': 'Physical Only', 'Split': split_type, 'Model': mname, 'R2': r2, 'MAE': mae})
        print(f"  {mname:20s} [{split_type:8s}]: R2={r2:+.4f} MAE={mae:.4f}")
    r2m, r2s = eval_tscv(X_phys, y, model)
    results.append({'Script': 'S1', 'FeatureSet': 'Physical Only', 'Split': 'tscv', 'Model': mname, 'R2': r2m, 'MAE': np.nan})
    print(f"  {mname:20s} [tscv    ]: R2={r2m:+.4f}+/-{r2s:.3f}")

# S2: Reduced features
print("\n=== S2: Reduced Features (Cumulative Hours + Physical) ===")
X_red = X_all[REDUCED]
for mname, model in models.items():
    for split_type in ['random', 'temporal']:
        r2, mae = eval_split(X_red, y, split_type, model)
        results.append({'Script': 'S2', 'FeatureSet': 'Reduced (9)', 'Split': split_type, 'Model': mname, 'R2': r2, 'MAE': mae})
        print(f"  {mname:20s} [{split_type:8s}]: R2={r2:+.4f} MAE={mae:.4f}")
    r2m, r2s = eval_tscv(X_red, y, model)
    results.append({'Script': 'S2', 'FeatureSet': 'Reduced (9)', 'Split': 'tscv', 'Model': mname, 'R2': r2m, 'MAE': np.nan})
    print(f"  {mname:20s} [tscv    ]: R2={r2m:+.4f}+/-{r2s:.3f}")

# S3: Forecasting reframe (70/15/15)
print("\n=== S3: Forecasting Reframe (70/15/15) ===")
n = len(y)
train_end = int(S3_TRAIN_FRAC * n)
val_end = int(S3_VAL_FRAC * n)
forecasting_results = []

for feat_label, X_sub in [('All (50)', X_all), ('Physical Only', X_phys)]:
    for mname, model in models.items():
        Xtr, ytr = X_sub.iloc[:train_end], y.iloc[:train_end]
        Xte, yte = X_sub.iloc[val_end:], y.iloc[val_end:]
        naive_pred = np.full(len(yte), ytr.mean())
        naive_mae = mean_absolute_error(yte, naive_pred)
        naive_r2 = r2_score(yte, naive_pred)
        sc = StandardScaler()
        m = model.__class__(**model.get_params())
        m.fit(sc.fit_transform(Xtr), ytr)
        yp = m.predict(sc.transform(Xte))
        r2, mae = r2_score(yte, yp), mean_absolute_error(yte, yp)
        beats_naive = mae < naive_mae
        results.append({'Script': 'S3', 'FeatureSet': feat_label, 'Split': '70/15/15', 'Model': mname, 'R2': r2, 'MAE': mae})
        forecasting_results.append({
            'FeatureSet': feat_label, 'Model': mname, 'R2': r2, 'MAE': mae,
            'Naive_R2': naive_r2, 'Naive_MAE': naive_mae, 'Beats_Naive': beats_naive
        })
        flag = "BEATS NAIVE" if beats_naive else "loses to naive"
        print(f"  {feat_label:15s} {mname:20s}: R2={r2:+.4f} MAE={mae:.4f} Naive_MAE={naive_mae:.4f} [{flag}]")

# Save results
rdf = pd.DataFrame(results)
rdf.to_csv(str(OUT / 'S1_S2_S3_combined_results.csv'), index=False)
pd.DataFrame(forecasting_results).to_csv(str(OUT / 'S3_forecasting_reframe.csv'), index=False)

# S4: protocol comparison table (random vs temporal split)
_leak = OUT / '1_data_leakage_results.csv'
if not _leak.is_file():
    raise FileNotFoundError(f"{_leak} not found. Run evaluation/analysis_1_data_leakage.py first.")
orig = pd.read_csv(_leak)
orig['Script'] = 'Original'
orig['FeatureSet'] = 'All (50)'
orig['Split'] = orig['Strategy'].map({'A_Random_Split': 'random', 'B_Temporal_Split': 'temporal', 'C_TSCV_5fold': 'tscv'})
orig['IsLeaky'] = orig['Split'] == 'random'
orig['RecommendForPaper'] = orig['Split'].isin(['temporal', 'tscv'])
rdf['IsLeaky'] = rdf['Split'] == 'random'
rdf['RecommendForPaper'] = rdf['Split'].isin(['temporal', 'tscv'])

summary = pd.concat([
    orig[['Script', 'FeatureSet', 'Split', 'Model', 'R2', 'MAE', 'IsLeaky', 'RecommendForPaper']],
    rdf[['Script', 'FeatureSet', 'Split', 'Model', 'R2', 'MAE', 'IsLeaky', 'RecommendForPaper']]
], ignore_index=True)
summary.to_csv(str(OUT / 'S4_protocol_comparison.csv'), index=False)

print("\n=== S4 Best Non-Leaky Results ===")
top = summary[~summary.IsLeaky].sort_values('R2', ascending=False).head(12)
print(top[['Script', 'FeatureSet', 'Split', 'Model', 'R2', 'MAE']].to_string(index=False))

print("\nAll strategy results saved.")
