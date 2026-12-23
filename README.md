# deg-prmap-eval

This evaluation and verification suite predicts the degradation parameter `deg_prmap` of an industrial centrifugal compressor from operating features. It compares a random 85/15 split for in-distribution condition monitoring with a chronological 85/15 split for temporal extrapolation.

The suite includes leakage checks, a range-constrained neural network, a Transformer sequence model, uncertainty quantification, Monte Carlo sensor-noise propagation and a risk-based alarm rule.

## Repository structure

```
├── config.py                                  # defaults, CC_* overrides, leakage guards, shared helpers
├── requirements.txt · LICENSE
├── src/
│   ├── feature_engineering.py                 # raw workbook → selected features; --audit-only for an existing table
│   └── run_benchmark.py                       # Table 6: random and temporal 85/15 benchmark
├── models/
│   └── 03_uncertainty_quantification.py       # reusable UQ classes (MC dropout, quantile, split conformal, ensemble)
├── evaluation/
│   ├── analysis_1_data_leakage.py             # random vs temporal vs time-series CV, horizons
│   ├── analysis_2_multicollinearity.py        # VIF and feature–target correlation
│   ├── analysis_3_time_sensitivity.py         # time-only vs physical-only feature sets
│   ├── run_strategies.py                      # strategies S1–S3 and S4 protocol comparison
│   ├── run_additional_analyses.py             # repeated random splits, blocked folds, nested selection
│   ├── analysis_5_pinn_sensitivity_pytorch.py # Table 8: range-constrained NN, penalty-weight sensitivity
│   ├── transformer_temporal.py                # Transformer (positional encoding) under chronological splits
│   ├── uq_robustness_suite.py                 # Tables 3, 4, 5 and 9, MC propagation, alarm rule
│   └── generate_figures.py                    # publication figures from results/
└── scripts/
    └── create_synthetic_fixture.py            # synthetic, schema-compatible data for smoke tests only
```

## Installation

Use **Python 3.11.9** and the package versions pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash); Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt      # CPU-only PyTorch: add --extra-index-url https://download.pytorch.org/whl/cpu
```

## Data availability

The plant operator owns the operational compressor data. The repository does not redistribute them. Analyses read a feature table (`CC_FEATURES_PATH`) in chronological row order with predictors, `Cumulative Hours` and the target `deg_prmap`.

Missing required input files raise explicit errors. Raw feature generation requires both the target and the operating-time column. Loading a precomputed feature table requires the target. No script substitutes synthetic data for missing inputs.

Optional inputs affect which analyses run and which predictors they use.

- Analyses use the available configured physical columns and warn when any are missing. The Transformer requires at least one physical predictor.
- Without `eff`, feature generation skips efficiency-based features.
- Without the row-aligned sensor file (for example, `engineered_features_sensors.csv`), the Monte Carlo analysis perturbs available physical predictors using training-set standard deviations and skips recomputation from raw sensors.

`src/feature_engineering.py` regenerates such a table from a raw workbook that contains the sensor columns (`Ps(Mpa)`, `Pd(Mpa)`, `Ts(c)`, `Td(c)`, `Nt(rpm)`, `Q(mm3/day)`), `Cumulative Hours` and `deg_prmap`. With `--audit-only` it instead audits an existing table. It removes unlabeled `Unnamed:*` spreadsheet columns and target-derived columns, then writes `results/clean_features_audited.csv` and `results/feature_engineering_audit.json`.

## Configuration

Defaults live in `config.py`. Any value can be overridden by an environment variable of the same name, or by a git-ignored `.env` file at the repository root with `KEY=VALUE` lines.

| Variable | Default | Meaning |
|---|---|---|
| `CC_RAW_DATA_PATH` | `data/raw_data.xlsx` | Raw operational workbook (`.xlsx` or `.csv`) |
| `CC_RAW_SHEET_PRIMARY` / `CC_RAW_SHEET_FALLBACK` | `Sheet1` / `Sheet3` | Worksheet to read |
| `CC_FEATURES_PATH` | `data/engineered_features.csv` | Feature table used by all analyses |
| `CC_TARGET_COLUMN` | `deg_prmap` | Regression target |
| `CC_PHYSICAL_FEATURES` | `GRAPH PR,Q must,LN(PR),LN(rauR),LN,Pd,pressure_rise,n(T)-1/n` | Physical_8 feature set |
| `CC_TIME_ANCHOR_FEATURE` | `Cumulative Hours` | Operating-time column (Reduced_9 = anchor + Physical_8) |
| `CC_TIME_KEYWORDS` | `time,cumulative,…,delta,_diff` | Substrings marking time-derived features (always extended by `rolling, _ma, ewma, trend, delta, _diff, sin_, cos_`) |
| `CC_SELECT_K` | `50` | Number of selected features |
| `CC_TEST_SIZE` | `0.15` | Test fraction for both protocols |
| `CC_RANDOM_STATE` | `42` | Canonical seed (Python, NumPy, scikit-learn, TensorFlow, PyTorch) |
| `CC_SEED_START` / `CC_N_REPEATS` | `10` / `30` | Seeds for repeated random splits and the 5-seed NN sweep |
| `CC_TSCV_SPLITS` | `5` | Time-series / K-fold CV folds |
| `CC_S3_TRAIN_FRAC` / `CC_S3_VAL_FRAC` | `0.70` / `0.85` | Chronological boundaries for strategy S3 |
| `CC_VAL_FRACTION` | `0.15` | Validation fraction for neural networks |
| `CC_SEQ_LEN` | `20` | Transformer look-back window |
| `CC_DEG_LOWER_BOUND` / `CC_DEG_UPPER_BOUND` | `0.5` / `3.5` | Admissible degradation range (range penalty, envelope audit) |

## Table and figure mapping

| Manuscript item | Script | Output in `results/` |
|---|---|---|
| Table 3 (UQ methods) | `evaluation/uq_robustness_suite.py` | `uq_methods_comparison.csv` |
| Table 4 (split distributions) | `evaluation/uq_robustness_suite.py` | `split_distribution_audit.csv` |
| Table 5 (feature sets and protocols) | `evaluation/uq_robustness_suite.py` | `benchmark_clean_summary.csv` |
| Table 6 (model benchmark) | `src/run_benchmark.py` | `benchmark_results.csv` |
| Table 8 (range-penalty sensitivity) | `evaluation/analysis_5_pinn_sensitivity_pytorch.py` | `range_constrained_nn_sensitivity.csv` |
| Table 9 (blocked UQ) | `evaluation/uq_robustness_suite.py` | `uq_blocked_5fold.csv` |
| Figure 6 (distribution shift) | `evaluation/generate_figures.py` | `figures/fig6_distribution_shift.png` |
| Figure 7 (range sensitivity and Monte Carlo propagation) | `evaluation/generate_figures.py` | `figures/fig10_range_sensitivity_and_mc.png` |
| Figure 8 (model comparison) | `evaluation/generate_figures.py` | `figures/fig8_advanced_model_comparison.png` |
| Figure 9 (UQ coverage and width) | `evaluation/generate_figures.py` | `figures/fig_uq_coverage_width.png` |
| Figure 10 (alarm timeline) | `evaluation/generate_figures.py` | `figures/fig_decision_timeline.png` |
| Figure 11 (temporal Transformer) | `evaluation/generate_figures.py` | `figures/fig9_transformer_temporal.png` |
| Figure 12 (feature impact) | `evaluation/generate_figures.py` | `figures/fig11_feature_impact.png` |

For Table 9, `uq_blocked_5fold.csv` stores one row per method and fold. The 1,060-sample analysis uses five contiguous chronological blocks of 212 samples each. Each block serves as the test set once. Table 9 reports the mean ± SD of each metric across the five folds for each method.

### Supporting outputs

| Analysis | Additional files in `results/` |
|---|---|
| Cross-validation and time sensitivity | `benchmark_cv.csv`, `3_time_sensitivity_results.csv` |
| Leakage, multicollinearity and validation protocols | `1_*.csv`, `2_vif_analysis.csv`, `S*_*.csv`, `repeated_random_*`, `blocked_temporal_*` |
| Transformer | `transformer_temporal_results.csv`, `transformer_temporal_predictions.csv`, `transformer_metadata.json` |
| Uncertainty, sensor noise and alarms | `epistemic_shift_summary.json`, `mc_sensor_noise_propagation.csv`, `ideal_vs_real_gas_bias.csv`, `decision_rules_and_envelope.csv` |

## Reproducing the results

**Feature selection and interpretation.** When generating features from raw data, `src/feature_engineering.py` ranks predictors by F-test and mutual information using all complete rows in the loaded dataset, before validation splits. Held-out targets can therefore influence which features enter the matrix. Treat results from this preselected matrix as exploratory.

The nested selection diagnostic in `evaluation/run_additional_analyses.py` fits a selector inside each training fold on the already selected matrix. Fully nested evaluation would repeat the initial supervised ranking inside each training fold using the full candidate set.

Run the commands below from the repository root in order. Later steps read outputs of earlier ones.

```bash
# 1. Features: regenerate from the raw workbook, or audit an existing CC_FEATURES_PATH table
python src/feature_engineering.py                # or: python src/feature_engineering.py --audit-only

# 2. Benchmark (Table 6)
python src/run_benchmark.py

# 3. Diagnostics
python evaluation/analysis_1_data_leakage.py
python evaluation/analysis_2_multicollinearity.py
python evaluation/analysis_3_time_sensitivity.py
python evaluation/run_strategies.py               # needs the analysis_1 output
python evaluation/run_additional_analyses.py

# 4. Neural models, UQ and robustness
python evaluation/analysis_5_pinn_sensitivity_pytorch.py
python evaluation/transformer_temporal.py
python evaluation/uq_robustness_suite.py --mc-runs 1000 --tau-deg 2.20 --tau-width 0.65
python models/03_uncertainty_quantification.py    # optional: standalone UQ class demonstration

# 5. Figures
python evaluation/generate_figures.py
```

### Smoke test without the proprietary data

```bash
python scripts/create_synthetic_fixture.py --out data/synthetic_fixture.csv
export CC_RAW_DATA_PATH=data/synthetic_fixture.csv CC_FEATURES_PATH=data/synthetic_features.csv
python src/feature_engineering.py
# then steps 2–5 above (use e.g. --mc-runs 50 for a quick run)
```

The fixture checks execution only. Its values have no physical meaning. If feature selection drops configured physical columns, a warning lists them and reports the actual predictor counts for `Physical_8` and `Reduced_9`. The group names stay fixed even when the counts are smaller.

## License

[MIT License](LICENSE)
