"""Additional validation and calibration analyses.

This script intentionally uses only numpy/pandas/scikit-learn/matplotlib so it can run
without TensorFlow/PyTorch. It creates results/ outputs supporting
repeated evaluation, blocked temporal validation, fold-nested feature
selection diagnostics, UQ calibration under random vs temporal splits, and dataset
profiling.

Limitation: these analyses use the selected feature table (CC_FEATURES_PATH), which
is already a selected feature set. Therefore, fold-nested SelectKBest here
is a diagnostic on the available feature matrix, not a fully end-to-end raw-data
feature-regeneration pipeline.
"""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]

# Configuration (config.py; overridable via CC_* environment variables)
import sys as _sys
_sys.path.insert(0, str(ROOT))
from config import settings, set_global_seed, results_dir, load_clean_features, is_time_feature, feature_groups

NEW_OUT = NEW_FIG = results_dir()

FEATURES_PATH = settings.path("CC_FEATURES_PATH")
RAW_XLSX = settings.path("CC_RAW_DATA_PATH")
RAW_SHEET_PRIMARY = settings.str("CC_RAW_SHEET_PRIMARY")
TARGET_COLUMN = settings.str("CC_TARGET_COLUMN")
TEST_SIZE = settings.float("CC_TEST_SIZE")
RANDOM_STATE = settings.int("CC_RANDOM_STATE")
set_global_seed(RANDOM_STATE)
SEED_START = settings.int("CC_SEED_START")
N_REPEATS = settings.int("CC_N_REPEATS")
TIME_ANCHOR = settings.str("CC_TIME_ANCHOR_FEATURE")

RANDOM_SEEDS = list(range(SEED_START, SEED_START + N_REPEATS))  # N_REPEATS repeats

MODELS = {
    "Ridge": Ridge(alpha=0.1),
    "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
    "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RANDOM_STATE),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=RANDOM_STATE),
}


def load_features():
    """Clean feature table and the named subsets (Reduced_9 = TIME_ANCHOR + Physical_8)."""
    X, y, _ = load_clean_features(FEATURES_PATH)
    df = pd.concat([X, y.rename(TARGET_COLUMN)], axis=1)
    feature_sets = feature_groups(X.columns)
    return df, X, y, feature_sets


def eval_model(model, Xtr, Xte, ytr, yte, scale=True):
    if scale:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", clone(model))])
    else:
        pipe = Pipeline([("model", clone(model))])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    return {
        "R2": r2_score(yte, pred),
        "MAE": mean_absolute_error(yte, pred),
        "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
    }


def repeated_random_evaluation(X, y, feature_sets):
    rows = []
    for fs_name, cols in feature_sets.items():
        if not cols:
            continue
        Xs = X[cols]
        for seed in RANDOM_SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=TEST_SIZE, random_state=seed, shuffle=True)
            for model_name, model in MODELS.items():
                met = eval_model(model, Xtr, Xte, ytr, yte)
                rows.append({"FeatureSet": fs_name, "Seed": seed, "Model": model_name, **met})
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["FeatureSet", "Model"], as_index=False).agg(
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        n=("R2", "count"),
    )
    raw.to_csv(NEW_OUT / "repeated_random_evaluation_raw.csv", index=False)
    summary.to_csv(NEW_OUT / "repeated_random_evaluation_summary.csv", index=False)

    # Figure: best models per feature set by mean R2
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = summary.pivot(index="FeatureSet", columns="Model", values="R2_mean")
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel(f"Mean R² over {N_REPEATS} random seeds")
    ax.set_title("Repeated random-split condition-monitoring evaluation")
    ax.axhline(0, color="black", lw=0.8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(NEW_FIG / "repeated_random_evaluation_summary.png", dpi=180)
    plt.close(fig)
    return summary


def blocked_temporal_folds(X, y, feature_sets):
    rows = []
    tscv = TimeSeriesSplit(n_splits=5)
    for fs_name, cols in feature_sets.items():
        if not cols:
            continue
        Xs = X[cols].reset_index(drop=True)
        for fold, (tr, te) in enumerate(tscv.split(Xs), start=1):
            Xtr, Xte = Xs.iloc[tr], Xs.iloc[te]
            ytr, yte = y.iloc[tr], y.iloc[te]
            naive = np.full(len(yte), ytr.mean())
            naive_mae = mean_absolute_error(yte, naive)
            naive_r2 = r2_score(yte, naive)
            for model_name, model in MODELS.items():
                met = eval_model(model, Xtr, Xte, ytr, yte)
                rows.append({
                    "FeatureSet": fs_name, "Fold": fold,
                    "TrainStart": int(tr[0]), "TrainEnd": int(tr[-1]),
                    "TestStart": int(te[0]), "TestEnd": int(te[-1]),
                    "Model": model_name, **met,
                    "Naive_R2": naive_r2, "Naive_MAE": naive_mae,
                    "MAE_vs_Naive_ratio": naive_mae / met["MAE"] if met["MAE"] else np.nan,
                })
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["FeatureSet", "Model"], as_index=False).agg(
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        Mean_MAE_vs_Naive=("MAE_vs_Naive_ratio", "mean"),
        n=("R2", "count"),
    )
    raw.to_csv(NEW_OUT / "blocked_temporal_folds_raw.csv", index=False)
    summary.to_csv(NEW_OUT / "blocked_temporal_folds_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = summary.pivot(index="FeatureSet", columns="Model", values="R2_mean")
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean R² over 5 expanding-window folds")
    ax.set_title("Blocked / expanding-window temporal validation")
    ax.axhline(0, color="black", lw=0.8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(NEW_FIG / "blocked_temporal_folds_summary.png", dpi=180)
    plt.close(fig)
    return summary


def nested_selectkbest_diagnostic(X, y):
    """Fit SelectKBest inside split/fold on the available precomputed feature matrix."""
    rows = []
    selected_rows = []
    ks = [8, 15, 25, min(44, X.shape[1])]
    protocols = []
    # temporal 85/15
    idx = int((1.0 - TEST_SIZE) * len(X))
    protocols.append(("temporal_85_15", 1, np.arange(idx), np.arange(idx, len(X))))
    # expanding folds
    for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=5).split(X), start=1):
        protocols.append(("tscv_5fold", fold, tr, te))

    for protocol, fold, tr, te in protocols:
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        for k in ks:
            for model_name, model in MODELS.items():
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("select", SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))),
                    ("model", clone(model)),
                ])
                pipe.fit(Xtr, ytr)
                pred = pipe.predict(Xte)
                met = {
                    "R2": r2_score(yte, pred),
                    "MAE": mean_absolute_error(yte, pred),
                    "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
                }
                rows.append({"Protocol": protocol, "Fold": fold, "K": k, "Model": model_name, **met})
                mask = pipe.named_steps["select"].get_support()
                selected = list(X.columns[mask])
                time_count = sum(is_time_feature(c) for c in selected)
                selected_rows.append({
                    "Protocol": protocol, "Fold": fold, "K": k, "Model": model_name,
                    "SelectedFeatures": "; ".join(selected),
                    "TimeFeatureCount": time_count,
                    "PhysicalOrOtherCount": len(selected) - time_count,
                })
    raw = pd.DataFrame(rows)
    selected_df = pd.DataFrame(selected_rows)
    summary = raw.groupby(["Protocol", "K", "Model"], as_index=False).agg(
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        n=("R2", "count"),
    )
    raw.to_csv(NEW_OUT / "nested_selectkbest_diagnostic_raw.csv", index=False)
    selected_df.to_csv(NEW_OUT / "nested_selectkbest_selected_features.csv", index=False)
    summary.to_csv(NEW_OUT / "nested_selectkbest_diagnostic_summary.csv", index=False)
    return summary


def interval_score(y_true, lower, upper, alpha=0.05):
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    width = upper - lower
    below = y_true < lower
    above = y_true > upper
    return np.mean(width + (2 / alpha) * (lower - y_true) * below + (2 / alpha) * (y_true - upper) * above)


def uq_analysis(X, y, feature_sets):
    rows = []
    preds_for_plot = []
    protocols = {
        "random_85_15": train_test_split(np.arange(len(y)), test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True),
        "temporal_85_15": (np.arange(int((1.0 - TEST_SIZE) * len(y))), np.arange(int((1.0 - TEST_SIZE) * len(y)), len(y))),
    }
    # normalize train_test_split tuple to index arrays
    protocols["random_85_15"] = (protocols["random_85_15"][0], protocols["random_85_15"][1])

    for fs_name in ["Physical_8", "Reduced_9", "All_clean"]:
        cols = feature_sets.get(fs_name, [])
        if not cols:
            continue
        Xs = X[cols].reset_index(drop=True)
        for proto, (tr, te) in protocols.items():
            Xtr, Xte = Xs.iloc[tr], Xs.iloc[te]
            ytr, yte = y.iloc[tr], y.iloc[te]
            sc = StandardScaler()
            Xtr_s = sc.fit_transform(Xtr)
            Xte_s = sc.transform(Xte)

            # Quantile GradientBoosting intervals (nonlinear, no scaling needed but already scaled consistently)
            q_models = {}
            q_preds = {}
            for q in [0.025, 0.5, 0.975]:
                m = GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=150, max_depth=3, random_state=RANDOM_STATE)
                m.fit(Xtr_s, ytr)
                q_models[q] = m
                q_preds[q] = m.predict(Xte_s)
            # Independently fitted quantile models can cross; report the rate, then sort
            # each sample's quantiles so the scored interval is monotone.
            q_stack = np.vstack([q_preds[0.025], q_preds[0.5], q_preds[0.975]])
            crossing_pct = float(np.mean(np.any(np.diff(q_stack, axis=0) < 0, axis=0)) * 100)
            lower, median, upper = np.sort(q_stack, axis=0)
            coverage = np.mean((yte.values >= lower) & (yte.values <= upper)) * 100
            width = np.mean(upper - lower)
            rows.append({
                "Protocol": proto, "FeatureSet": fs_name, "Method": "GBR_quantile",
                "R2": r2_score(yte, median), "MAE": mean_absolute_error(yte, median),
                "Coverage95_pct": coverage, "MeanWidth": width,
                "IntervalScore95": interval_score(yte.values, lower, upper),
                "Crossing_pct": crossing_pct,
            })
            if fs_name == "Physical_8" and proto == "temporal_85_15":
                for i, (truth, lo, med, hi) in enumerate(zip(yte.values, lower, median, upper)):
                    preds_for_plot.append({"Index": int(te[i]), "y": truth, "lower": lo, "median": med, "upper": hi})

            # Ensemble disagreement interval: percentiles over diverse models
            members = [
                Ridge(alpha=0.1),
                ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
                RandomForestRegressor(n_estimators=150, max_depth=8, random_state=RANDOM_STATE),
                GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=RANDOM_STATE),
            ]
            mpreds = []
            for m in members:
                mm = clone(m)
                mm.fit(Xtr_s, ytr)
                mpreds.append(mm.predict(Xte_s))
            mpreds = np.vstack(mpreds)
            ens_mean = mpreds.mean(axis=0)
            ens_lower = np.percentile(mpreds, 2.5, axis=0)
            ens_upper = np.percentile(mpreds, 97.5, axis=0)
            rows.append({
                "Protocol": proto, "FeatureSet": fs_name, "Method": "Ensemble_disagreement",
                "R2": r2_score(yte, ens_mean), "MAE": mean_absolute_error(yte, ens_mean),
                "Coverage95_pct": np.mean((yte.values >= ens_lower) & (yte.values <= ens_upper)) * 100,
                "MeanWidth": np.mean(ens_upper - ens_lower),
                "IntervalScore95": interval_score(yte.values, ens_lower, ens_upper),
                "Crossing_pct": 0.0,
            })
    uq = pd.DataFrame(rows)
    uq.to_csv(NEW_OUT / "uq_random_vs_temporal.csv", index=False)
    pd.DataFrame(preds_for_plot).to_csv(NEW_OUT / "uq_temporal_physical_predictions.csv", index=False)

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric in zip(axes, ["Coverage95_pct", "MeanWidth"]):
        pivot = uq.pivot_table(index=["Protocol", "FeatureSet"], columns="Method", values=metric)
        pivot.plot(kind="bar", ax=ax)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.3)
        if metric == "Coverage95_pct":
            ax.axhline(95, color="red", ls="--", lw=1, label="Nominal 95%")
        ax.tick_params(axis="x", rotation=60)
    fig.suptitle("UQ calibration: random condition monitoring vs temporal extrapolation")
    fig.tight_layout()
    fig.savefig(NEW_FIG / "uq_random_vs_temporal.png", dpi=180)
    plt.close(fig)

    if preds_for_plot:
        pdf = pd.DataFrame(preds_for_plot)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(pdf["Index"], pdf["y"], label="True", color="black")
        ax.plot(pdf["Index"], pdf["median"], label="Quantile median", color="steelblue")
        ax.fill_between(pdf["Index"].values.astype(float), pdf["lower"].values.astype(float), pdf["upper"].values.astype(float), color="steelblue", alpha=0.2, label="95% PI")
        ax.set_title("Temporal UQ example: Physical 8 features, quantile GBR")
        ax.set_xlabel("Chronological index")
        ax.set_ylabel("deg_prmap")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(NEW_FIG / "uq_temporal_physical_prediction_interval.png", dpi=180)
        plt.close(fig)
    return uq


def dataset_profile(df, X, y, feature_sets):
    profile = []
    profile.append({"Item": "Feature table", "Value": FEATURES_PATH.name})
    profile.append({"Item": "Rows after dropna", "Value": str(len(df))})
    profile.append({"Item": "Clean predictors (Unnamed and target-derived columns removed)", "Value": str(X.shape[1])})
    profile.append({"Item": "Target min", "Value": f"{y.min():.6f}"})
    profile.append({"Item": "Target max", "Value": f"{y.max():.6f}"})
    profile.append({"Item": "Target mean", "Value": f"{y.mean():.6f}"})
    profile.append({"Item": "Target std", "Value": f"{y.std():.6f}"})
    profile.append({"Item": "Lag-1 target autocorrelation", "Value": f"{y.autocorr(lag=1):.6f}"})
    for fs, cols in feature_sets.items():
        profile.append({"Item": f"Feature count: {fs}", "Value": str(len(cols))})

    # Raw workbook info if available
    if RAW_XLSX.exists() and RAW_XLSX.suffix.lower() in ('.xlsx', '.xls'):
        xl = pd.ExcelFile(RAW_XLSX)
        profile.append({"Item": "Raw workbook", "Value": RAW_XLSX.name})
        profile.append({"Item": "Raw workbook sheets", "Value": ", ".join(xl.sheet_names)})
        raw = pd.read_excel(RAW_XLSX, sheet_name=RAW_SHEET_PRIMARY)
        profile.append({"Item": "Raw Sheet1 rows", "Value": str(raw.shape[0])})
        profile.append({"Item": "Raw Sheet1 columns", "Value": str(raw.shape[1])})
        for col in ["time", "date", "Ps(Mpa)", "Pd(Mpa)", "Ts(c)", "Td(c)", "Nt(rpm)", "Q(mm3/day)"]:
            if col in raw.columns:
                profile.append({"Item": f"Raw non-null count: {col}", "Value": str(raw[col].notna().sum())})
        profile.append({"Item": "Sampling frequency", "Value": "Nominally 2-hourly in early rows; raw date/time columns are incomplete or irregular."})
        profile.append({"Item": "Maintenance/cleaning events", "Value": "Not recorded in the dataset."})
        profile.append({"Item": "Gas composition changes", "Value": "Not recorded in the dataset."})
        profile.append({"Item": "Sensor recalibration", "Value": "Not recorded in the dataset."})
        profile.append({"Item": "External validation", "Value": "No separate compressor or operating-cycle validation dataset is available."})

    prof = pd.DataFrame(profile)
    prof.to_csv(NEW_OUT / "dataset_profile.csv", index=False)

    md = ["# Dataset profile", "", "Generated from the project data files. Items marked as not identifiable are not recorded in the dataset.", "", "| Item | Value |", "|---|---|"]
    for _, row in prof.iterrows():
        md.append(f"| {row['Item']} | {str(row['Value']).replace('|', '/')} |")
    (NEW_OUT / "dataset_profile.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return prof


def main():
    df, X, y, feature_sets = load_features()
    metadata = {
        "features_table": FEATURES_PATH.name,
        "n_rows": int(len(df)),
        "n_predictors_available": int(X.shape[1]),
        "feature_sets": {k: v for k, v in feature_sets.items()},
        "limitation": "Feature selection was run once on the full table (exploratory selected set); the nested SelectKBest diagnostic quantifies its effect.",
    }
    (NEW_OUT / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rep = repeated_random_evaluation(X, y, feature_sets)
    block = blocked_temporal_folds(X, y, feature_sets)
    nested = nested_selectkbest_diagnostic(X, y)
    uq = uq_analysis(X, y, feature_sets)
    prof = dataset_profile(df, X, y, feature_sets)

    summary_lines = [
        "# Additional analysis summary",
        "",
        "## Limitation",
        "Feature selection was fitted once on the full table (exploratory selected set); `nested_selectkbest_*` files repeat the selection inside each training fold.",
        "",
        "## Generated outputs",
        "- `repeated_random_evaluation_raw.csv` and `repeated_random_evaluation_summary.csv`",
        "- `blocked_temporal_folds_raw.csv` and `blocked_temporal_folds_summary.csv`",
        "- `nested_selectkbest_diagnostic_raw.csv`, `nested_selectkbest_selected_features.csv`, `nested_selectkbest_diagnostic_summary.csv`",
        "- `uq_random_vs_temporal.csv` and UQ prediction files",
        "- `dataset_profile.csv` / `.md`",
        "- figures in `results/`",
        "",
        "## Headline repeated random evaluation (top rows by R²_mean)",
        rep.sort_values("R2_mean", ascending=False).head(12).to_string(index=False),
        "",
        "## Headline blocked temporal validation (top rows by R²_mean)",
        block.sort_values("R2_mean", ascending=False).head(12).to_string(index=False),
        "",
        "## UQ random vs temporal",
        uq.to_string(index=False),
    ]
    (NEW_OUT / "additional_analysis_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("Additional analyses complete.")
    print(f"Outputs: {NEW_OUT}")
    print(f"Figures: {NEW_FIG}")


if __name__ == "__main__":
    main()
