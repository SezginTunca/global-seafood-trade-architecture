#!/usr/bin/env python3
"""
04_validate_against_comtrade.py
External validation of the BACI HS92 panel against UN Comtrade reported flows
for 2020-2024:
1. Annual world totals: BACI (reconciled FOB) vs Comtrade exports (FOB) and imports (CIF).
2. Exporter totals: Pearson/Spearman correlation of log values, top-20 table.
3. Bilateral pair totals: correlation of log values for pairs reported by exporter.
4. Empirical CIF/FOB ratio for pairs reported by both exporter and importer.

Outputs: data/summary/validation/*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lib.paths import OUT_SUMMARY_DIR, ensure_dir, resolve_input

OUT = OUT_SUMMARY_DIR / "validation"
YEARS = range(2020, 2025)


def corr(a: np.ndarray, b: np.ndarray) -> dict:
    m = (a > 0) & (b > 0)
    la, lb = np.log(a[m]), np.log(b[m])
    return dict(
        n=int(m.sum()),
        pearson_log=round(float(stats.pearsonr(la, lb)[0]), 4),
        spearman=round(float(stats.spearmanr(a[m], b[m])[0]), 4),
    )


def summarize_cif_fob(df_sub: pd.DataFrame, scope_label: str) -> pd.DataFrame:
    if df_sub.empty:
        return pd.DataFrame()
    rows = []
    for yr, g in df_sub.groupby(level=0):
        rows.append(
            {
                "Year": yr,
                "n_pairs": len(g),
                "aggregate_ratio": g["CIF"].sum() / g["FOB"].sum(),
                "median_pair_ratio": g["ratio"].median(),
                "p25": g["ratio"].quantile(0.25),
                "p75": g["ratio"].quantile(0.75),
                "scope": scope_label,
            }
        )
    return pd.DataFrame(rows).set_index("Year")


def main():
    ensure_dir(OUT)
    baci_path = resolve_input(
        "derived/analysis_panel_v2.parquet",
        "data/derived/analysis_panel_v2.parquet",
        description="analysis_panel_v2.parquet",
    )
    ct_path = resolve_input(
        "derived/analysis_bilateral_panel_1996_2023.parquet",
        "data/derived/analysis_bilateral_panel_1996_2023.parquet",
        description="UN Comtrade bilateral validation parquet",
    )

    b = pd.read_parquet(baci_path, columns=["Year", "Exporter_ISO3", "Importer_ISO3", "Value_USD"])
    b = b[b.Year.isin(YEARS)]
    iso = set(b.Exporter_ISO3) | set(b.Importer_ISO3)

    c = pd.read_parquet(
        ct_path,
        columns=["Year", "Trade_Flow", "Reporter_ISO3", "Partner_ISO3", "partner2Code", "Trade_Value_USD", "Is_Mirror_Reconstructed"],
    )
    c = c[
        c.Year.isin(YEARS)
        & ~c.Is_Mirror_Reconstructed
        & (c.partner2Code == 0)
        & c.Reporter_ISO3.isin(iso)
        & c.Partner_ISO3.isin(iso)
        & (c.Reporter_ISO3 != c.Partner_ISO3)
    ]
    ex = c[c.Trade_Flow == "EXPORT"].groupby(["Year", "Reporter_ISO3", "Partner_ISO3"]).Trade_Value_USD.sum()
    im = c[c.Trade_Flow == "IMPORT"].groupby(["Year", "Partner_ISO3", "Reporter_ISO3"]).Trade_Value_USD.sum()
    ex.index.names = im.index.names = ["Year", "Exporter_ISO3", "Importer_ISO3"]

    # 1. World totals
    tot = pd.DataFrame(
        {
            "BACI_FOB_bn": b.groupby("Year").Value_USD.sum() / 1e9,
            "Comtrade_exports_FOB_bn": ex.groupby("Year").sum() / 1e9,
            "Comtrade_imports_CIF_bn": im.groupby("Year").sum() / 1e9,
            "Comtrade_exporters_reporting": ex.reset_index().groupby("Year").Exporter_ISO3.nunique(),
            "Comtrade_importers_reporting": im.reset_index().groupby("Year").Importer_ISO3.nunique(),
        }
    )
    tot.round(3).to_csv(OUT / "world_totals_2020_2024.csv")
    print(tot.round(2).to_string())

    # 2. Exporter totals
    bex = b.groupby(["Year", "Exporter_ISO3"]).Value_USD.sum()
    cex = ex.groupby(["Year", "Exporter_ISO3"]).sum()
    j = pd.concat([bex.rename("BACI"), cex.rename("Comtrade")], axis=1, join="inner")
    rows = [dict(Year=y, level="exporter", **corr(g.BACI.values, g.Comtrade.values)) for y, g in j.groupby(level=0)]
    if 2023 in j.index.get_level_values(0):
        top = j.loc[2023].sort_values("BACI", ascending=False).head(20).div(1e9).round(3)
        top["ratio"] = (top.BACI / top.Comtrade).round(3)
        top.to_csv(OUT / "top20_exporters_2023.csv")

    # 3. Bilateral pairs
    bp = b.groupby(["Year", "Exporter_ISO3", "Importer_ISO3"]).Value_USD.sum()
    jp = pd.concat([bp.rename("BACI"), ex.rename("Comtrade")], axis=1, join="inner")
    rows += [dict(Year=y, level="pair", **corr(g.BACI.values, g.Comtrade.values)) for y, g in jp.groupby(level=0)]
    cr = pd.DataFrame(rows)
    cr.to_csv(OUT / "correlations_2020_2024.csv", index=False)
    print(cr.to_string(index=False))

    # 4. Empirical CIF/FOB ratios
    m = pd.concat([ex.rename("FOB"), im.rename("CIF")], axis=1, join="inner")
    m = m[(m.FOB > 0) & (m.CIF > 0)].copy()
    m["ratio"] = m.CIF / m.FOB

    parts = [
        summarize_cif_fob(m, "all pairs"),
        summarize_cif_fob(m[m.FOB >= 1e6], "pairs FOB>=USD 1m"),
    ]
    if "RUS" in m.index.get_level_values("Exporter_ISO3"):
        parts.append(summarize_cif_fob(m.xs("RUS", level="Exporter_ISO3"), "Russia as exporter"))

    cf = pd.concat([p for p in parts if not p.empty]).round(3)
    cf.to_csv(OUT / "empirical_cif_fob_ratios.csv")
    print(cf.to_string())


if __name__ == "__main__":
    main()
