"""
Traditional-ML benchmark (Table 6) on the audited clean feature matrix.

Every model is a ``Pipeline(StandardScaler, regressor)`` so scaling statistics are
learned from training rows only. Two protocols are evaluated:

* ``random_85_15``   – shuffled split (in-distribution condition monitoring), KFold CV;
* ``temporal_85_15`` – chronological split (extrapolation), TimeSeriesSplit CV.

Outputs (``results/``):
    benchmark_results.csv  Model, Split, Train_R2, Test_R2, Test_MAE, Test_RMSE, Overfitting, Train_Time_s
    benchmark_cv.csv       Model, Split, CV_Scheme, CV_R2_Mean, CV_R2_Std (training block only)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_clean_features, results_dir, set_global_seed, settings

try:
    import xgboost as xgb
except ImportError:
    xgb = None
    print("xgboost not installed; XGBoost rows are skipped.", file=sys.stderr)
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
    print("lightgbm not installed; LightGBM rows are skipped.", file=sys.stderr)

TEST_SIZE = settings.float("CC_TEST_SIZE")
RS = set_global_seed(settings.int("CC_RANDOM_STATE"))
N_CV = settings.int("CC_TSCV_SPLITS")


def model_zoo():
    """Regressors with explicit hyperparameters; each Ridge alpha is its own row."""
    m = {
        'LinearRegression': LinearRegression(),
        'Ridge_alpha1.0': Ridge(alpha=1.0),
        'Ridge_alpha0.1': Ridge(alpha=0.1),
        'Ridge_alpha0.001': Ridge(alpha=0.001),
        'Lasso_alpha0.01': Lasso(alpha=0.01, max_iter=10000),
        'Lasso_alpha0.001': Lasso(alpha=0.001, max_iter=10000),
        'ElasticNet_alpha0.01': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000),
        'ElasticNet_alpha0.001': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
        'DecisionTree': DecisionTreeRegressor(max_depth=10, random_state=RS),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=5, random_state=RS),
        'RandomForest_tuned': RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_split=10, random_state=RS),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=RS),
        'GradientBoosting_tuned': GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=RS),
        'SVR_RBF': SVR(kernel='rbf', C=1.0, epsilon=0.1),
        'SVR_Linear': SVR(kernel='linear', C=1.0, epsilon=0.1),
        'SVR_RBF_tuned': SVR(kernel='rbf', C=10.0, epsilon=0.01, gamma='scale'),
        'Ensemble_Linear': VotingRegressor([
            ('ridge', Ridge(alpha=0.1)),
            ('elastic', ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000)),
            ('lasso', Lasso(alpha=0.001, max_iter=10000))]),
        'Ensemble_Mixed': VotingRegressor([
            ('elastic', ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000)),
            ('rf', RandomForestRegressor(n_estimators=50, max_depth=10, random_state=RS)),
            ('gb', GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=5, random_state=RS))]),
    }
    if xgb is not None:
        m['XGBoost'] = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=RS, n_jobs=1)
        m['XGBoost_tuned'] = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=RS, n_jobs=1)
    if lgb is not None:
        m['LightGBM'] = lgb.LGBMRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=RS, verbose=-1, n_jobs=1)
        m['LightGBM_tuned'] = lgb.LGBMRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, random_state=RS, verbose=-1, n_jobs=1)
    return m


def splits(X, y):
    """Index pairs for the two protocols (rows are in chronological order)."""
    n_test = int(round(TEST_SIZE * len(X)))
    idx = np.arange(len(X))
    tr_r, te_r = train_test_split(idx, test_size=n_test, random_state=RS, shuffle=True)
    return {
        'random_85_15': (np.sort(tr_r), np.sort(te_r), KFold(N_CV, shuffle=True, random_state=RS)),
        'temporal_85_15': (idx[:-n_test], idx[-n_test:], TimeSeriesSplit(N_CV)),
    }


def evaluate(name, estimator, X, y, tr, te, cv):
    pipe = Pipeline([('scaler', StandardScaler()), ('model', estimator)])
    t0 = time.perf_counter()
    pipe.fit(X.iloc[tr], y.iloc[tr])
    train_time = time.perf_counter() - t0
    p_tr, p_te = pipe.predict(X.iloc[tr]), pipe.predict(X.iloc[te])
    train_r2, test_r2 = r2_score(y.iloc[tr], p_tr), r2_score(y.iloc[te], p_te)
    cv_scores = cross_val_score(Pipeline([('scaler', StandardScaler()), ('model', estimator)]),
                                X.iloc[tr], y.iloc[tr], cv=cv, scoring='r2')
    return {
        'Train_R2': train_r2,
        'Test_R2': test_r2,
        'Test_MAE': mean_absolute_error(y.iloc[te], p_te),
        'Test_RMSE': float(np.sqrt(mean_squared_error(y.iloc[te], p_te))),
        'Overfitting': train_r2 - test_r2,
        'Train_Time_s': train_time,
    }, (cv_scores.mean(), cv_scores.std())


def main():
    X, y, report = load_clean_features()
    print(f"Clean feature matrix: {X.shape[0]} rows x {X.shape[1]} predictors "
          f"(dropped: {report['dropped_unnamed_columns'] + report['dropped_target_derived_columns']})")
    rows, cv_rows = [], []
    for split_name, (tr, te, cv) in splits(X, y).items():
        print(f"\n[{split_name}] train={len(tr)} test={len(te)}")
        for name, est in model_zoo().items():
            metrics, (cv_mean, cv_std) = evaluate(name, est, X, y, tr, te, cv)
            rows.append({'Model': name, 'Split': split_name, **metrics})
            cv_rows.append({'Model': name, 'Split': split_name, 'CV_Scheme': type(cv).__name__,
                            'CV_R2_Mean': cv_mean, 'CV_R2_Std': cv_std})
            print(f"  {name:24s} test R²={metrics['Test_R2']:+.4f}  MAE={metrics['Test_MAE']:.4f}")

    cols = ['Model', 'Split', 'Train_R2', 'Test_R2', 'Test_MAE', 'Test_RMSE', 'Overfitting', 'Train_Time_s']
    out = (pd.DataFrame(rows)[cols]
           .sort_values(['Split', 'Test_R2'], ascending=[True, False]).round(4))
    out.to_csv(results_dir() / 'benchmark_results.csv', index=False)
    pd.DataFrame(cv_rows).round(4).to_csv(results_dir() / 'benchmark_cv.csv', index=False)
    for split_name, grp in out.groupby('Split'):
        print(f"\nTop 10 ({split_name}):")
        print(grp.head(10).to_string(index=False))
    print(f"\nWritten: {results_dir() / 'benchmark_results.csv'}")


if __name__ == '__main__':
    main()
