#!/usr/bin/env python3
"""
03_build_analysis_panel.py
Builds the harmonized v2 analysis panel from BACI HS92 (1995-2024):
- Single HS92 nomenclature across all years.
- Reconciled FOB values from CEPII BACI.
- Constant 2015 USD deflation via US BLS CPI-U (CUUR0000SA0).
- Quantity-unit outlier filter: positive-quantity records with nominal unit value
  outside [0.10, 500.0] USD/kg are flagged (Qty_Outlier_Flag=True, Has_Qty=False)
  while retaining all Value_USD records.
- Non-country aggregates excluded with an explicit list.

Outputs:
- data/derived/analysis_panel_v2.parquet
- data/summary/yearly_totals_v2.csv
- data/summary/quantity_outlier_audit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lib.paths import (
    OUT_DERIVED_DIR,
    OUT_SUMMARY_DIR,
    ensure_dir,
    resolve_input,
)

OUT_PARQUET = OUT_DERIVED_DIR / "analysis_panel_v2.parquet"

BASE_YEAR = 2015
NON_COUNTRY = {"S19", "E19", "X1", "W00", "ALL", "EUR", "_X", "OAS", "XXX", "N/A"}


def main():
    ensure_dir(OUT_SUMMARY_DIR)
    ensure_dir(OUT_PARQUET.parent)

    in_parquet = resolve_input(
        "derived/baci_hs92_seafood_1995_2024.parquet",
        "data/derived/baci_hs92_seafood_1995_2024.parquet",
        description="baci_hs92_seafood_1995_2024.parquet (run 02_ingest_baci_hs92.py first)",
    )
    cpi_path = resolve_input(
        "config/deflators/us_cpi_u_annual.csv",
        "deflators/us_cpi_u_annual.csv",
        description="us_cpi_u_annual.csv",
    )
    df = pd.read_parquet(in_parquet)
    df = df[~df.Exporter_ISO3.isin(NON_COUNTRY) & ~df.Importer_ISO3.isin(NON_COUNTRY)].copy()
    df = df[df.Exporter_ISO3 != df.Importer_ISO3].copy()

    cpi = pd.read_csv(cpi_path).set_index("year")["cpi_u"]
    assert BASE_YEAR in cpi.index and set(df.Year.unique()) <= set(cpi.index), (
        "CPI series does not cover all panel years"
    )
    df["Deflator"] = cpi.loc[BASE_YEAR] / df.Year.map(cpi)
    df["Value_Real_USD"] = df.Value_USD * df.Deflator

    qty_pos = df.Quantity_t.notna() & (df.Quantity_t > 0)
    uv_nom = np.full(len(df), np.nan, dtype=float)
    np.divide(
        df["Value_USD"].to_numpy(dtype=float),
        df["Quantity_t"].to_numpy(dtype=float) * 1000.0,
        out=uv_nom,
        where=qty_pos.to_numpy(dtype=bool),
    )
    qty_outlier = qty_pos & ((uv_nom < 0.10) | (uv_nom > 500.0))
    df["Qty_Outlier_Flag"] = qty_outlier
    df["Has_Qty"] = qty_pos & (~qty_outlier)

    # Save deterministic quantity-outlier audit log
    bad = df[qty_outlier].copy()
    bad["UV_nom_USD_kg"] = bad["Value_USD"] / (bad["Quantity_t"] * 1000.0)
    top_bad = (
        bad.sort_values("Quantity_t", ascending=False)
        .head(10)[["Year", "Exporter_ISO3", "Importer_ISO3", "HS92_Code", "Value_USD", "Quantity_t", "UV_nom_USD_kg"]]
        .to_dict(orient="records")
    )
    audit = {
        "rule": "Keep positive-quantity records with nominal unit value in [0.10, 500.0] USD/kg for quantity/UV metrics; retain all Value_USD.",
        "total_rows": int(len(df)),
        "pos_qty_rows": int(qty_pos.sum()),
        "outlier_rows": int(qty_outlier.sum()),
        "outlier_row_pct_of_pos": round(float(qty_outlier.sum() / qty_pos.sum() * 100.0), 4),
        "outlier_val_pct_of_pos": round(float(bad["Value_USD"].sum() / df.loc[qty_pos, "Value_USD"].sum() * 100.0), 4),
        "outlier_qty_Mt_removed": round(float(bad["Quantity_t"].sum() / 1e6), 4),
        "outlier_2016_qty_Mt_removed": round(float(bad.loc[bad["Year"] == 2016, "Quantity_t"].sum() / 1e6), 4),
        "top_10_outliers": top_bad,
    }
    with open(OUT_SUMMARY_DIR / "quantity_outlier_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    df.to_parquet(OUT_PARQUET, index=False)

    q = df[df.Has_Qty]
    tot = df.groupby("Year").agg(
        Value_nominal_bn=("Value_USD", lambda x: x.sum() / 1e9),
        Value_real2015_bn=("Value_Real_USD", lambda x: x.sum() / 1e9),
    ).join(
        q.groupby("Year").agg(
            Qty_Mt=("Quantity_t", lambda x: x.sum() / 1e6),
            V_withqty=("Value_Real_USD", "sum"),
            Q_withqty=("Quantity_t", "sum"),
        )
    )
    tot["UV_real_USD_per_kg"] = tot.V_withqty / (tot.Q_withqty * 1000.0)
    tot["Qty_coverage_value_share"] = q.groupby("Year").Value_USD.sum() / df.groupby("Year").Value_USD.sum()
    tot = tot.drop(columns=["V_withqty", "Q_withqty"]).round(4)
    tot.to_csv(OUT_SUMMARY_DIR / "yearly_totals_v2.csv")
    print(f"Saved {OUT_PARQUET}: {len(df):,} rows; {df.Exporter_ISO3.nunique()} exporters, {df.Importer_ISO3.nunique()} importers")
    print(tot.to_string())


if __name__ == "__main__":
    main()
