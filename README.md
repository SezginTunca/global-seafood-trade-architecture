# Processing Bottlenecks Reshape Geopolitical Trade Shocks and Threaten Aquatic Food Security

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

This repository contains the replication **code, documentation, and high-resolution publication figures** for:

> **"Processing bottlenecks reshape geopolitical trade shocks and threaten aquatic food security"**  
> **Author:** Sezgin Tunca (ORCID: [0000-0001-6840-1466](https://orcid.org/0000-0001-6840-1466))  
> **Affiliation:** Department of Business and Sustainability, University of Southern Denmark, Campusvej 55, DK-5230 Odense M, Denmark  
> **Target Journal:** *One Earth* (Cell Press)  
> *(A permanent Zenodo archival DOI will be minted upon manuscript acceptance.)*

> **Data Policy:** **No datasets are distributed inside this repository.** Primary archives (`CEPII BACI HS92 V202601`, `UN Comtrade`, `FAOSTAT Food Balance Sheets`, `US BLS CPI-U CUUR0000SA0`, `Natural Earth 1:50m/1:110m`, `FishBase`/`SeaLifeBase`), derived Parquet panels, configuration mappings, and generated output tables reside strictly outside the repository (configured via `SEAFOOD_DATA_ROOT` or auto-detected in the parent workspace `data/` directory). See [data/README.md](data/README.md) for instructions.

---

## Repository Structure

```
repository/
├── .gitignore                          # Excludes all .csv/.parquet/.geojson/.xlsx/.json data files
├── .zenodo.json                        # Zenodo archival metadata
├── CITATION.cff                        # Citation File Format metadata
├── LICENSE                             # MIT (code) & CC BY 4.0 (figures/docs)
├── environment.yml                     # Conda environment definition
├── requirements.txt                    # Pip dependencies specification
├── run_replication.py                  # Master verification & optional replication runner
├── code/                               # End-to-end Python pipeline
│   ├── 01_build_hs92_taxonomy.py       # Base HS92 commodity classification builder
│   ├── 02_ingest_baci_hs92.py          # CEPII BACI HS92 V202601 streaming ingestion
│   ├── 03_build_analysis_panel.py      # Constant-2015 USD CPI deflation & [0.10, 500] UV filter
│   ├── 04_validate_against_comtrade.py # BACI FOB vs. raw UN Comtrade cross-validation
│   ├── 05_one_earth_metrics.py         # Annual HS6 HIIT/VIIT, LWE, trophic spreads & Net-Import Exposure
│   ├── 06_one_earth_econometrics.py    # 3-/4-way FE PPML gravity, mirror tests, RI & sensitivity bounds
│   ├── 07_build_one_earth_figures.py   # Generates Figures 1–6 (174 mm) & Figures S1–S10
│   ├── 08_build_graphical_abstract.py  # Generates 1,200 x 1,200 px Graphical Abstract
│   ├── lib/
│   │   ├── paths.py                    # External DATA_HOME / SEAFOOD_DATA_ROOT resolver
│   │   └── wiley_style.py              # Okabe-Ito palettes & shared figure style helpers
│   └── README.md
├── data/
│   └── README.md                       # External open-archive download & layout guide
└── figures/
    ├── main/                           # Graphical Abstract + Figures 1–6 (PNG, TIFF, PDF)
    └── supplementary/                  # Figures S1–S10 (400 DPI PNG + vector PDF)
```

---

## Quick Start

```bash
# 1. Set up Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Point to your external data directory (optional if running inside the local workspace)
export SEAFOOD_DATA_ROOT=/path/to/external_seafood_data

# 3. Verify zero datasets in repository, dependencies, figure assets, and external ledgers (if present)
python3 run_replication.py
```

---

## Full Replication Pipeline (With External Open Data)

With primary public datasets stored under `$SEAFOOD_DATA_ROOT` (see [data/README.md](data/README.md)), run the upstream panel preparation (`code/01`–`04`) followed by the *One Earth* analytical, econometric, and figure pipeline (`code/05`–`08`):

```bash
python3 code/01_build_hs92_taxonomy.py
python3 code/02_ingest_baci_hs92.py
python3 code/03_build_analysis_panel.py
python3 code/04_validate_against_comtrade.py
python3 code/06_one_earth_econometrics.py
python3 code/05_one_earth_metrics.py
python3 code/07_build_one_earth_figures.py
python3 code/08_build_graphical_abstract.py
```

Or run `run_replication.py --run-econometrics --run-metrics --rebuild-figures` after placing external inputs in `$SEAFOOD_DATA_ROOT`. All generated derived tables and JSON ledgers write strictly to `$SEAFOOD_DATA_ROOT/replication_outputs/one_earth/`, keeping this repository free of dataset files.

---

## Citation

```bibtex
@article{tunca2026processing,
  title={Processing bottlenecks reshape geopolitical trade shocks and threaten aquatic food security},
  author={Tunca, Sezgin},
  journal={One Earth},
  year={2026}
}
```

---

## License

- **Code & Software:** [MIT License](LICENSE)
- **Figures & Documentation:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE)
