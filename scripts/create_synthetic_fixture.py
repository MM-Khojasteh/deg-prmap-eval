"""
Create a schema-compatible SYNTHETIC raw dataset for smoke-testing the pipeline.

The operational dataset used in the article is proprietary. This script writes an
artificial table with the same column names so the full pipeline can be executed
end to end. Results obtained on it have no physical or scientific meaning.

It is never called by the analysis scripts; run it explicitly:

    python scripts/create_synthetic_fixture.py --out data/synthetic_fixture.csv [--xlsx] [--rows 1060]

then point the pipeline at it, e.g.

    CC_RAW_DATA_PATH=data/synthetic_fixture.csv python src/feature_engineering.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_fixture(n_rows, seed):
    rng = np.random.default_rng(seed)
    hours = np.cumsum(rng.uniform(1.5, 2.5, n_rows)) * 10
    t = hours / hours.max()
    ps = rng.normal(4.5, 0.15, n_rows)
    pr = np.clip(1.40 - 0.10 * t + rng.normal(0, 0.03, n_rows), 1.12, 1.73)
    pd_ = ps * pr
    ts = rng.normal(25, 3, n_rows)
    gamma, eta = 1.3, np.clip(0.82 - 0.06 * t + rng.normal(0, 0.01, n_rows), 0.6, 0.9)
    td = (ts + 273.15) * (1 + (pr ** ((gamma - 1) / gamma) - 1) / eta) - 273.15
    nt = np.clip(rng.normal(4500, 250, n_rows), 3600, 5200)
    q = rng.normal(35, 3, n_rows)
    n_poly = 1.0 / (1.0 - np.log((td + 273.15) / (ts + 273.15)) / np.log(pr))
    deg = np.clip(1.0 + 1.4 * t ** 1.3 + 0.5 * (1.40 - pr) + rng.normal(0, 0.05, n_rows), 0.6, 3.4)
    return pd.DataFrame({
        'Ps(Mpa)': ps, 'Pd(Mpa)': pd_, 'Ts(c)': ts, 'Td(c)': td, 'Nt(rpm)': nt, 'Q(mm3/day)': q,
        'Cumulative Hours': hours,
        'GRAPH PR': pr + rng.normal(0, 0.01, n_rows),
        'Q must': q * (1 + rng.normal(0, 0.02, n_rows)),
        'LN(PR)': np.log(pr),
        'LN(rauR)': np.log((pd_ / (td + 273.15)) / (ps / (ts + 273.15))),
        'LN': np.log((td + 273.15) / (ts + 273.15)),
        'n(T)-1/n': (n_poly - 1) / n_poly,
        'eff': eta * 100,
        'deg_prmap': deg,
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=REPO_ROOT / 'data' / 'synthetic_fixture.csv')
    ap.add_argument('--rows', type=int, default=1060)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--xlsx', action='store_true', help='also write an .xlsx copy (sheet "Sheet1"; needs openpyxl)')
    args = ap.parse_args()
    df = make_fixture(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"SYNTHETIC fixture ({len(df)} rows, {df.shape[1]} columns) written to {args.out}")
    if args.xlsx:
        xlsx = args.out.with_suffix('.xlsx')
        df.to_excel(xlsx, sheet_name='Sheet1', index=False)
        print(f"SYNTHETIC fixture workbook written to {xlsx}")


if __name__ == '__main__':
    main()
