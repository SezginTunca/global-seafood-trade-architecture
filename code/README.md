# Empirical & Visualization Scripts Guide

All Python scripts in this directory use [lib/paths.py](lib/paths.py) to read inputs strictly from the external `DATA_HOME` (`$SEAFOOD_DATA_ROOT` or the parent workspace `data/` directory) and write all derived CSV/JSON tables strictly to `<DATA_HOME>/replication_outputs/one_earth/`. Only publication figures (`figures/main/`, `figures/supplementary/`) are written inside `repository/`.

## Pipeline Overview

| Script | Stage | Description | Output Location |
| :--- | :--- | :--- | :--- |
| `01_build_hs92_taxonomy.py` | Taxonomy | Maps HS92 six-digit seafood codes to commercial species groups and processing forms | `<DATA_HOME>/replication_outputs/config/` |
| `02_ingest_baci_hs92.py` | Ingestion | Streams CEPII BACI HS92 (`V202601`) CSVs via DuckDB with key-uniqueness checks | `<DATA_HOME>/replication_outputs/derived/` |
| `03_build_analysis_panel.py` | Panel | Applies constant-2015 USD CPI-U deflation (`CUUR0000SA0`) and `[0.10, 500.0]` USD/kg filter | `<DATA_HOME>/replication_outputs/derived/` |
| `04_validate_against_comtrade.py` | Validation | Cross-checks mirror-harmonized BACI FOB against raw UN Comtrade declarations and CIF/FOB ratios | `<DATA_HOME>/replication_outputs/summary/` |
| `05_one_earth_metrics.py` | Metrics & Exposure | Computes 99-code edible series, indicative LWE, annual HS6 HIIT/VIIT (`77.45%`), Hub Intermediation, clean-bloc trophic spreads, `175`-system Net-Import Exposure Index, and `one_earth_claims_ledger.json` | `<DATA_HOME>/replication_outputs/one_earth/` |
| `06_one_earth_econometrics.py` | Econometrics | Runs three- and four-way FE PPML Section 301 tariffs and Russia sanctions models, clean 150/200-pair randomization inference, covariance-propagated Rambachan–Roth sensitivity bounds, partner-mirror checks, and HS17/HS22 whitefish tonnage decompositions | `<DATA_HOME>/replication_outputs/one_earth/econometrics/` |
| `07_build_one_earth_figures.py` | Main & SI Figures | Generates **Figures 1–6** (`figures/main/`, 600 DPI PNG / 300 DPI TIFF / PDF) and **Figures S1–S10** (`figures/supplementary/`, 400 DPI PNG / PDF) at 174 mm double-column width | `figures/main/`, `figures/supplementary/` |
| `08_build_graphical_abstract.py` | Graphical Abstract | Generates the 1,200 x 1,200 px (300 DPI) three-tier Graphical Abstract | `figures/main/Graphical_Abstract.*` |

## Shared Libraries (`lib/`)

- `lib/paths.py`: Resolves external `DATA_HOME` / `OUT_BASE` paths and prevents storing datasets inside `repository/`.
- `lib/wiley_style.py`: Shared Okabe-Ito colorblind-safe palettes, canonical economy/bloc names, microstate coordinates, and high-DPI figure export helpers.
