"""
Feature engineering for compressor degradation prediction.

Builds time, polynomial-time, physics-based and causal lag features from the raw
operational workbook, ranks candidates by the mean of F-test and mutual-information
ranks, keeps the top ``CC_SELECT_K`` and writes them to ``CC_FEATURES_PATH``.

Implemented formulas (t = row index i, N = number of rows, H = CC_TIME_ANCHOR_FEATURE):
    time_normalized = H / (max(H) + 1)            (operating-hours based)
    time_log        = ln(1 + 1000 * time_normalized)
    flow_coefficient (phi proxy) = Q / (Nt + 1)
    pressure_rise   = Pd - Ps;  temp_rise = Td - Ts;  power_proxy = Q * pressure_rise
    PR              = Pd / (Ps + 0.001)
Polytropic efficiency and specific work are not computed here; when the raw sheet
already contains them they enter as ordinary candidate columns.

Causality rules: lags use positive shifts and rolling statistics use trailing
windows; no backward filling. Rows lacking history for a selected feature are
dropped. Target-derived columns and unlabeled ``Unnamed:*`` spreadsheet columns
are never candidates.

Usage:
    python src/feature_engineering.py              # raw workbook -> CC_FEATURES_PATH
    python src/feature_engineering.py --audit-only # audit an existing CC_FEATURES_PATH table
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (REPO_ROOT, settings, set_global_seed, results_dir,
                    target_derived_columns, is_time_feature, sensor_table_path, clean_feature_frame)

RAW_DATA_PATH = settings.path("CC_RAW_DATA_PATH")
SHEET_PRIMARY = settings.str("CC_RAW_SHEET_PRIMARY")
SHEET_FALLBACK = settings.str("CC_RAW_SHEET_FALLBACK")
SELECT_K = settings.int("CC_SELECT_K")
FEATURES_PATH = settings.path("CC_FEATURES_PATH")
TARGET = settings.str("CC_TARGET_COLUMN")
TIME_ANCHOR = settings.str("CC_TIME_ANCHOR_FEATURE")
RANDOM_STATE = settings.int("CC_RANDOM_STATE")
SENSOR_COLUMNS = ['Ps', 'Pd', 'Ts', 'Td', 'Nt', 'Q', 'time_normalized']
MAX_NAN_FRACTION = 0.05  # candidate columns missing in >5% of rows are excluded, not imputed


class CompressorFeatureEngineering:
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.df = None
        self.audit = {}
        self.sensors = None

    def load_and_clean_data(self):
        """Load the raw workbook, normalise column names and derive PR and absolute temperatures."""
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"Raw data workbook not found: {self.data_path}. "
                "Set CC_RAW_DATA_PATH to the operational dataset (see README, Data Availability)."
            )
        if self.data_path.suffix.lower() == ".csv":
            self.df = pd.read_csv(self.data_path)
        else:
            excel_file = pd.ExcelFile(self.data_path)
            sheet = SHEET_PRIMARY if SHEET_PRIMARY in excel_file.sheet_names else SHEET_FALLBACK
            self.df = pd.read_excel(self.data_path, sheet_name=sheet)

        self.df = self.df.rename(columns={
            'Ps(Mpa)': 'Ps', 'Pd(Mpa)': 'Pd', 'Ts(c)': 'Ts', 'Td(c)': 'Td',
            'Nt(rpm)': 'Nt', 'Q(mm3/day)': 'Q',
        })
        for col in ['Ps', 'Pd', 'Ts', 'Td', 'Nt', 'Q']:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        missing = [c for c in (TARGET, TIME_ANCHOR) if c not in self.df.columns]
        if missing:
            raise ValueError(f"Required column(s) missing from {self.data_path}: {missing}")

        n_raw = len(self.df)
        critical = [c for c in ['Ps', 'Pd', 'Nt', 'Q', TARGET, TIME_ANCHOR] if c in self.df.columns]
        self.df = self.df.dropna(subset=critical).reset_index(drop=True)

        # 0.001 guards against division by zero for idle samples.
        if {'Ps', 'Pd'} <= set(self.df.columns):
            self.df['PR'] = self.df['Pd'] / (self.df['Ps'] + 0.001)
        if 'Ts' in self.df.columns:
            self.df['Ts.1'] = self.df['Ts'] + 273.15
        if 'Td' in self.df.columns:
            self.df['Td.1'] = self.df['Td'] + 273.15
        if 'eff' not in self.df.columns:
            print("Note: no 'eff' column in raw data; efficiency-based features are skipped.")

        self.audit.update({
            "raw_rows": int(n_raw),
            "rows_after_critical_dropna": int(len(self.df)),
            "raw_columns": int(self.df.shape[1]),
            "has_eff_column": bool('eff' in self.df.columns),
        })
        print(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df

    def create_critical_time_features(self):
        """Time-trend, periodic and time x operating-condition interaction features."""
        print("\nCreating time-based features...")
        time_hours = self.df[TIME_ANCHOR].astype(float).values
        t = time_hours / (time_hours.max() + 1)

        self.df['time_index'] = np.arange(len(self.df))
        self.df['time_normalized'] = t
        self.df['time_squared'] = t ** 2
        self.df['time_cubed'] = t ** 3
        self.df['time_sqrt'] = np.sqrt(t)
        self.df['time_log'] = np.log1p(t * 1000)

        # Periodic components; one period spans the full record (assumed ~1 year).
        for label, cycles in (('annual', 1), ('monthly', 12), ('weekly', 52)):
            self.df[f'time_sin_{label}'] = np.sin(2 * np.pi * t * cycles)
            self.df[f'time_cos_{label}'] = np.cos(2 * np.pi * t * cycles)

        if 'PR' in self.df.columns:
            self.df['time_x_PR'] = t * self.df['PR']
            self.df['time_squared_x_PR'] = t ** 2 * self.df['PR']
            self.df['time_x_PR_squared'] = t * self.df['PR'] ** 2
            # Expanding statistics use only observations up to and including t.
            self.df['cumulative_PR_stress'] = self.df['PR'].expanding().mean() * t
            self.df['cumulative_PR_variance'] = self.df['PR'].expanding().std() * t
        if 'Nt' in self.df.columns:
            self.df['time_x_speed'] = t * self.df['Nt'] / 1000
            self.df['time_squared_x_speed'] = t ** 2 * self.df['Nt'] / 1000
        if 'Q' in self.df.columns:
            self.df['time_x_flow'] = t * self.df['Q']
            self.df['time_squared_x_flow'] = t ** 2 * self.df['Q']
        if 'eff' in self.df.columns:
            self.df['time_x_eff'] = t * self.df['eff']
            self.df['time_x_eff_loss'] = t * (100 - self.df['eff'])
            self.df['cumulative_eff_degradation'] = (self.df['eff'].iloc[0] - self.df['eff']).expanding().mean()

        self.df['time_diff'] = self.df['time_normalized'].diff().fillna(0.0)
        return self.df

    def create_polynomial_time_features(self, degree=3):
        """Polynomial combinations of the three core time encodings (originals excluded)."""
        time_core = self.df[['time_normalized', 'time_sqrt', 'time_log']].values
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        time_poly = poly.fit_transform(time_core)
        names = poly.get_feature_names_out(['time_norm', 'time_sqrt', 'time_log'])
        for i, name in enumerate(names):
            if i >= 3:
                self.df[f'poly_{name}'] = time_poly[:, i]
        print(f"Added {time_poly.shape[1] - 3} polynomial time features (degree={degree})")
        return self.df

    def create_physics_based_features(self):
        """Thermodynamic proxies: flow coefficient, temperature/pressure rise, power."""
        if {'Nt', 'Q'} <= set(self.df.columns):
            self.df['flow_coefficient'] = self.df['Q'] / (self.df['Nt'] + 1)
        if {'Td.1', 'Ts.1'} <= set(self.df.columns):
            self.df['temp_rise'] = self.df['Td.1'] - self.df['Ts.1']
        if {'Pd', 'Ps'} <= set(self.df.columns):
            self.df['pressure_rise'] = self.df['Pd'] - self.df['Ps']
        if 'Q' in self.df.columns and 'pressure_rise' in self.df.columns:
            self.df['power_proxy'] = self.df['Q'] * self.df['pressure_rise']
        return self.df

    def create_lag_features(self):
        """Causal lags 1/2/5, first difference and trailing 5-sample mean; leading NaNs are kept."""
        for col in [c for c in ['PR', 'eff', 'Nt', 'Q'] if c in self.df.columns]:
            self.df[f'{col}_lag1'] = self.df[col].shift(1)
            self.df[f'{col}_lag2'] = self.df[col].shift(2)
            self.df[f'{col}_lag5'] = self.df[col].shift(5)
            self.df[f'{col}_diff'] = self.df[col].diff()
            self.df[f'{col}_ma5'] = self.df[col].rolling(5, min_periods=1).mean()
        return self.df

    def select_best_features(self, X, y, k):
        """Rank features by the mean of F-test and mutual-information ranks; keep the top k."""
        k = min(k, X.shape[1])
        f_scores = SelectKBest(f_regression, k=k).fit(X, y).scores_
        mi_scores = mutual_info_regression(X, y, random_state=RANDOM_STATE)
        scores = pd.DataFrame({'feature': X.columns, 'f_score': f_scores, 'mi_score': mi_scores})
        scores['combined_rank'] = (scores['f_score'].rank(ascending=False)
                                   + scores['mi_score'].rank(ascending=False)) / 2
        scores = scores.sort_values('combined_rank', kind='mergesort').reset_index(drop=True)
        return scores.head(k)['feature'].tolist(), scores

    def prepare_final_dataset(self, n_features=SELECT_K):
        """Build the candidate matrix, enforce leakage guards and select the top features."""
        df = self.df
        unnamed = [c for c in df.columns if str(c).startswith('Unnamed')]
        leaky = target_derived_columns(df.drop(columns=unnamed), TARGET)
        if leaky:
            print(f"Leakage guard: removed target-derived columns {leaky}")
        candidates = df.drop(columns=unnamed + leaky + [TARGET]).select_dtypes(include=[np.number])
        assert not set(target_derived_columns(pd.concat([candidates, df[TARGET]], axis=1), TARGET)), \
            "target-derived predictor survived the leakage guard"

        nan_frac = candidates.isna().mean()
        sparse = nan_frac[nan_frac > MAX_NAN_FRACTION].index.tolist()
        constant = [c for c in candidates.columns if candidates[c].nunique(dropna=True) <= 1]
        candidates = candidates.drop(columns=sorted(set(sparse) | set(constant)))

        complete = candidates.notna().all(axis=1)
        selected, scores = self.select_best_features(candidates[complete], df.loc[complete, TARGET], n_features)

        out = pd.concat([df[selected], df[TARGET]], axis=1)
        n_before = len(out)
        out = out.dropna()
        sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
        self.sensors = df.loc[out.index, sensor_cols].reset_index(drop=True)
        out = out.reset_index(drop=True)

        self.audit.update({
            "n_candidate_columns": int(candidates.shape[1]),
            "excluded_unnamed_columns": unnamed,
            "excluded_target_derived_columns": leaky,
            "excluded_sparse_columns": sparse,
            "excluded_constant_columns": constant,
            "rows_used_for_selection": int(complete.sum()),
            "n_selected_features": len(selected),
            "rows_dropped_missing_history": int(n_before - len(out)),
            "n_rows_output": int(len(out)),
            "n_time_features_selected": int(sum(is_time_feature(c) for c in selected)),
            "selected_features": selected,
        })
        print(f"Selected {len(selected)} of {candidates.shape[1]} candidates; output {out.shape}")
        return out[selected], out[TARGET], scores

    def save_features(self, X, y, filename=FEATURES_PATH):
        """Write selected features plus target; never overwrite a feature table outside data/."""
        filename = Path(filename)
        if filename.exists() and REPO_ROOT / "data" not in filename.resolve().parents:
            redirected = results_dir() / "clean_features_audited.csv"
            print(f"{filename} is an existing external table; writing audited features to {redirected}")
            filename = redirected
        filename.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([X, y.rename(TARGET)], axis=1).to_csv(filename, index=False)
        # Row-aligned raw sensor readings, used only for Monte Carlo noise propagation.
        self.sensors.to_csv(sensor_table_path(filename), index=False)
        with open(results_dir() / "selected_feature_names.txt", 'w', encoding='utf-8') as f:
            for feat in X.columns:
                f.write(f"{'time' if is_time_feature(feat) else 'other'}\t{feat}\n")
        self.audit["output_path"] = str(filename.relative_to(REPO_ROOT)) if REPO_ROOT in filename.parents else filename.name
        print(f"Saved {X.shape[1]} features x {X.shape[0]} rows to {filename}")
        return filename


def audit_existing_table():
    """Audit an existing CC_FEATURES_PATH table without modifying it.

    Writes results/clean_features_audited.csv (Unnamed and target-derived columns removed)
    and results/feature_engineering_audit.json.
    """
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Feature table not found: {FEATURES_PATH}")
    raw = pd.read_csv(FEATURES_PATH)
    X, y, report = clean_feature_frame(raw, TARGET)
    out = results_dir() / "clean_features_audited.csv"
    pd.concat([X, y.rename(TARGET)], axis=1).to_csv(out, index=False)
    audit = {"mode": "audit_existing_table", "source_table": FEATURES_PATH.name,
             "n_predictors_in_source": int(raw.shape[1] - 1), **report,
             "n_time_features": int(sum(is_time_feature(c) for c in X.columns)),
             "clean_predictors": list(X.columns), "output_path": "results/clean_features_audited.csv"}
    (results_dir() / "feature_engineering_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"{FEATURES_PATH.name}: {raw.shape[1] - 1} predictors -> {X.shape[1]} clean "
          f"(removed {report['dropped_unnamed_columns'] + report['dropped_target_derived_columns']})")
    return X, y


def main():
    if "--audit-only" in sys.argv:
        return audit_existing_table()
    set_global_seed(RANDOM_STATE)
    fe = CompressorFeatureEngineering(RAW_DATA_PATH)
    fe.load_and_clean_data()
    fe.create_critical_time_features()
    fe.create_polynomial_time_features(degree=3)
    fe.create_physics_based_features()
    fe.create_lag_features()
    X, y, scores = fe.prepare_final_dataset(n_features=SELECT_K)
    fe.save_features(X, y)
    scores.to_csv(results_dir() / "feature_selection_scores.csv", index=False)
    (results_dir() / "feature_engineering_audit.json").write_text(json.dumps(fe.audit, indent=2))
    print(f"Time features among selected: {fe.audit['n_time_features_selected']}/{X.shape[1]}")
    return X, y


if __name__ == "__main__":
    main()
