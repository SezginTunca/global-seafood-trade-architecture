#!/usr/bin/env python3
"""
02_ingest_baci_hs92.py
Extracts aquatic-food trade flows (HS92 0301-0307, 1604, 1605) from
CEPII BACI HS92 V202601 (1995-2024).

BACI values are reconciled FOB in thousand current USD (converted to USD);
quantities are in metric tonnes. Citation: Gaulier & Zignago (2010), CEPII WP 2010-23.

Outputs:
- data/derived/baci_hs92_seafood_1995_2024.parquet
- data/summary/baci_hs92_seafood_yearly_totals.csv
"""
from __future__ import annotations

import glob
import sys
import zipfile
from pathlib import Path

import duckdb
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

OUT_PARQUET = OUT_DERIVED_DIR / "baci_hs92_seafood_1995_2024.parquet"
OUT_TOTALS = OUT_SUMMARY_DIR / "baci_hs92_seafood_yearly_totals.csv"
SCOPE = tuple([f"030{i}" for i in range(1, 8)] + ["1604", "1605"])


def main():
    ensure_dir(OUT_PARQUET.parent)
    ensure_dir(OUT_TOTALS.parent)

    tax_path = resolve_input(
        "config/hs92_species_taxonomy.csv",
        description="hs92_species_taxonomy.csv (run 01_build_hs92_taxonomy.py first)",
    )
    baci_dir = resolve_input(
        "raw/baci",
        "external/baci",
        "data/raw/baci",
        "data/external/baci",
        description="CEPII BACI HS92 V202601 raw folder or zip",
    )
    extract_dir = baci_dir / "BACI_HS92_V202601"
    zip_path = baci_dir / "BACI_HS92_V202601.zip"

    if not extract_dir.is_dir():
        if not zip_path.exists():
            raise FileNotFoundError(
                f"Neither {extract_dir} nor {zip_path} exists. Download BACI_HS92_V202601.zip from CEPII."
            )
        print(f"Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)

    year_files = sorted(glob.glob(str(extract_dir / "**" / "BACI_HS92_Y*_V*.csv"), recursive=True))
    if not year_files:
        raise FileNotFoundError(f"No BACI yearly CSV files found under {extract_dir}")

    ccode_files = sorted(glob.glob(str(extract_dir / "**" / "country_codes_*.csv"), recursive=True))
    ccodes = (
        Path(ccode_files[0])
        if ccode_files
        else resolve_input(
            "external/baci/BACI_HS92_V202601/country_codes_V202601.csv",
            "config/country_codes_V202601.csv",
            description="BACI country_codes CSV",
        )
    )

    print(f"{len(year_files)} yearly files: {Path(year_files[0]).name} .. {Path(year_files[-1]).name}")

    tax = pd.read_csv(tax_path, dtype=str)
    con = duckdb.connect()
    con.register("tax", tax)
    cc = pd.read_csv(ccodes, dtype=str)
    cc.columns = [c.lower() for c in cc.columns]
    con.register("cc", cc[["country_code", "country_iso3"]])

    files_sql = "[" + ",".join(f"'{f}'" for f in year_files) + "]"
    scope_sql = ",".join(f"'{s}'" for s in SCOPE)
    q = f"""
    WITH raw AS (
        SELECT CAST(TRIM(t) AS INTEGER) AS Year, TRIM(i) AS i, TRIM(j) AS j,
               LPAD(TRIM(k), 6, '0') AS HS92_Code,
               CAST(TRIM(v) AS DOUBLE) * 1000.0 AS Value_USD,
               TRY_CAST(NULLIF(TRIM(CAST(q AS VARCHAR)), 'NA') AS DOUBLE) AS Quantity_t
        FROM read_csv({files_sql}, header=true, all_varchar=true)
    )
    SELECT r.Year, ce.country_iso3 AS Exporter_ISO3, ci.country_iso3 AS Importer_ISO3, r.HS92_Code,
           r.Value_USD, r.Quantity_t, tax.Species_Group, tax.Processing_Form
    FROM raw r
    LEFT JOIN cc ce ON ce.country_code = r.i
    LEFT JOIN cc ci ON ci.country_code = r.j
    LEFT JOIN tax ON tax.HS92_Code = r.HS92_Code
    WHERE SUBSTR(r.HS92_Code, 1, 4) IN ({scope_sql})
    """
    df = con.execute(q).df()

    # Integrity assertions
    unmapped = df[df.Species_Group.isna()].HS92_Code.unique()
    assert len(unmapped) == 0, f"Unmapped HS92 codes: {unmapped}"
    no_iso = df[df.Exporter_ISO3.isna() | df.Importer_ISO3.isna()]
    assert len(no_iso) == 0, f"{len(no_iso)} rows with unmapped country codes"
    dup = df.duplicated(["Year", "Exporter_ISO3", "Importer_ISO3", "HS92_Code"]).sum()
    assert dup == 0, f"{dup} duplicate keys"
    assert (df.Value_USD >= 0).all()

    df.to_parquet(OUT_PARQUET, index=False)
    s = (
        df.groupby("Year")
        .agg(
            Value_bn=("Value_USD", lambda x: x.sum() / 1e9),
            Qty_Mt=("Quantity_t", lambda x: x.sum() / 1e6),
            Qty_missing_share=("Quantity_t", lambda x: x.isna().mean()),
            Exporters=("Exporter_ISO3", "nunique"),
            Importers=("Importer_ISO3", "nunique"),
            Rows=("Value_USD", "size"),
        )
        .round(3)
    )
    s.to_csv(OUT_TOTALS)
    print(f"Saved {OUT_PARQUET}: {len(df):,} rows")
    print(f"Saved {OUT_TOTALS}")


if __name__ == "__main__":
    main()
