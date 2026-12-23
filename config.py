"""
Central configuration and shared data utilities for the compressor degradation pipeline.

Every parameter has a repository-relative default (``DEFAULTS``). Any value can be
overridden with an environment variable of the same name, either exported in the
shell or placed in an optional, git-ignored ``.env`` file at the repository root.
Real environment variables take precedence over ``.env`` entries.

All scripts write their outputs below ``RESULTS_DIR`` (``<repo>/results``),
independent of the current working directory.
"""

import os
import re
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"

DEFAULTS = {
    # Data locations (relative paths resolve against REPO_ROOT).
    "CC_RAW_DATA_PATH": "data/raw_data.xlsx",
    "CC_RAW_SHEET_PRIMARY": "Sheet1",
    "CC_RAW_SHEET_FALLBACK": "Sheet3",
    "CC_FEATURES_PATH": "data/engineered_features.csv",
    # Target and feature groups (column names of the operational dataset).
    "CC_TARGET_COLUMN": "deg_prmap",
    "CC_PHYSICAL_FEATURES": "GRAPH PR,Q must,LN(PR),LN(rauR),LN,Pd,pressure_rise,n(T)-1/n",
    "CC_TIME_ANCHOR_FEATURE": "Cumulative Hours",
    "CC_TIME_KEYWORDS": "time,cumulative,poly_time,lag,index,sin_,cos_,rolling,_ma,ewma,trend,delta,_diff",
    "CC_SELECT_K": "50",
    # Validation protocol.
    "CC_TEST_SIZE": "0.15",
    "CC_RANDOM_STATE": "42",
    "CC_SEED_START": "10",
    "CC_N_REPEATS": "30",
    "CC_TSCV_SPLITS": "5",
    "CC_S3_TRAIN_FRAC": "0.70",
    "CC_S3_VAL_FRAC": "0.85",
    "CC_VAL_FRACTION": "0.15",
    "CC_SEQ_LEN": "20",
    # Admissible degradation range used by the range penalty and the envelope audit.
    "CC_DEG_LOWER_BOUND": "0.5",
    "CC_DEG_UPPER_BOUND": "3.5",
}

# Substrings that always mark a column as time-derived, in addition to CC_TIME_KEYWORDS,
# so rolling/trend/delta proxies are never classified as physical measurements.
REQUIRED_TIME_KEYWORDS = (
    "time", "cumulative", "poly_time", "lag", "index", "sin_", "cos_",
    "rolling", "_ma", "ewma", "trend", "delta", "_diff",
)

# Name fragments of columns computed from the degradation target (never valid predictors).
TARGET_DERIVED_PATTERNS = ("degradation_rate", "degradation_acceleration", "prmap", "effmap")


def _load_dotenv():
    """Load ``KEY=VALUE`` pairs from ``REPO_ROOT/.env`` without overriding the environment."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    with env_file.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


_load_dotenv()


class Settings:
    """Typed accessors for the ``CC_*`` parameters."""

    def raw(self, name):
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value
        if name not in DEFAULTS:
            raise KeyError(f"Unknown configuration variable '{name}'.")
        return DEFAULTS[name]

    def str(self, name):
        return self.raw(name)

    def int(self, name):
        return int(self.raw(name))

    def float(self, name):
        return float(self.raw(name))

    def bool(self, name):
        return self.raw(name).strip().lower() in ("1", "true", "yes", "on")

    def path(self, name):
        """Absolute path; relative values resolve against the repository root."""
        expanded = Path(os.path.expanduser(self.raw(name)))
        return expanded if expanded.is_absolute() else (REPO_ROOT / expanded).resolve()

    def list(self, name, sep=","):
        return [item.strip() for item in self.raw(name).split(sep) if item.strip()]


settings = Settings()


def results_dir(*parts):
    """``RESULTS_DIR/<parts>``, created if needed."""
    path = RESULTS_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def time_keywords():
    """CC_TIME_KEYWORDS united with REQUIRED_TIME_KEYWORDS (order preserved, lower-case)."""
    seen = []
    for kw in list(settings.list("CC_TIME_KEYWORDS")) + list(REQUIRED_TIME_KEYWORDS):
        kw = kw.lower()
        if kw not in seen:
            seen.append(kw)
    return seen


def is_time_feature(name, keywords=None):
    keywords = time_keywords() if keywords is None else keywords
    lname = str(name).lower()
    return any(kw in lname for kw in keywords)


def target_derived_columns(df, target):
    """Predictor columns computed from the target, by name or by exact affine identity (|r| > 0.9999)."""
    import numpy as np

    flagged = []
    y = df[target].astype(float)
    for col in df.columns:
        if col == target:
            continue
        lname = str(col).lower()
        if target.lower() in lname or any(p in lname for p in TARGET_DERIVED_PATTERNS):
            flagged.append(col)
            continue
        s = df[col]
        if np.issubdtype(s.dtype, np.number) and s.std() > 0:
            r = np.corrcoef(s.astype(float), y)[0, 1]
            if np.isfinite(r) and abs(r) > 0.9999:
                flagged.append(col)
    return flagged


def clean_feature_frame(df, target=None):
    """Return ``(X, y, report)``: undocumented ``Unnamed:*`` and target-derived columns removed.

    ``Unnamed:*`` columns are unlabeled spreadsheet helper columns whose provenance
    cannot be documented, so they are excluded from every predictor set.
    """
    target = settings.str("CC_TARGET_COLUMN") if target is None else target
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in feature table.")
    unnamed = [c for c in df.columns if re.match(r"^Unnamed:\s*\d+", str(c))]
    df = df.drop(columns=unnamed)
    leaky = target_derived_columns(df, target)
    df = df.drop(columns=leaky)
    non_numeric = [c for c in df.columns if c != target and not _is_numeric(df[c])]
    df = df.drop(columns=non_numeric)
    n_before = len(df)
    df = df.dropna().reset_index(drop=True)
    X = df.drop(columns=[target])
    y = df[target].astype(float)
    report = {
        "n_rows": int(len(df)),
        "n_rows_dropped_nan": int(n_before - len(df)),
        "n_predictors_clean": int(X.shape[1]),
        "dropped_unnamed_columns": unnamed,
        "dropped_target_derived_columns": leaky,
        "dropped_non_numeric_columns": non_numeric,
    }
    return X, y, report


def _is_numeric(series):
    import numpy as np
    return np.issubdtype(series.dtype, np.number)


def load_clean_features(path=None):
    """Load CC_FEATURES_PATH (or ``path``) and apply :func:`clean_feature_frame`."""
    import pandas as pd

    path = settings.path("CC_FEATURES_PATH") if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature table not found: {path}. Run `python src/feature_engineering.py` "
            "or set CC_FEATURES_PATH."
        )
    return clean_feature_frame(pd.read_csv(path))


def sensor_table_path(features_path=None):
    """Row-aligned raw sensor table written next to the feature table (``<stem>_sensors.csv``)."""
    features_path = settings.path("CC_FEATURES_PATH") if features_path is None else Path(features_path)
    return features_path.with_name(features_path.stem + "_sensors.csv")


def feature_groups(columns):
    """Build the named predictor subsets and report any missing physical columns."""
    columns = list(columns)
    configured = settings.list("CC_PHYSICAL_FEATURES")
    physical = [c for c in configured if c in columns]
    missing = [c for c in configured if c not in columns]
    anchor = settings.str("CC_TIME_ANCHOR_FEATURE")
    time_only = [c for c in columns if is_time_feature(c)]
    reduced = ([anchor] if anchor in columns else []) + physical
    if missing:
        warnings.warn(
            f"Missing physical columns: {', '.join(missing)}. "
            f"Actual predictor counts: Physical_8={len(physical)}, Reduced_9={len(reduced)}.",
            stacklevel=2,
        )
    return {
        "All_clean": columns,
        "Time_only": time_only,
        "Physical_8": physical,
        "Reduced_9": reduced,
    }


def set_global_seed(seed=None):
    """Seed Python and NumPy, plus TensorFlow / PyTorch if the caller already imported them.

    Call after the framework imports so only frameworks in use are seeded.
    """
    import random

    import numpy as np

    seed = settings.int("CC_RANDOM_STATE") if seed is None else int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    if "tensorflow" in sys.modules:
        tf = sys.modules["tensorflow"]
        tf.keras.utils.set_random_seed(seed)
        tf.random.set_seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)
    return seed
