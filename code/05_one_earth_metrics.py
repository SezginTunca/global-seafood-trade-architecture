#!/usr/bin/env python3
"""
05_one_earth_metrics.py

Computes global aquatic food trade metrics, annual HS6 HIIT/VIIT decompositions,
network intermediation indices, LWE and feed-adjusted trophic sensitivities,
net-import exposure rankings, and the consolidated verification ledger.

All inputs resolve via `lib.paths` (`$SEAFOOD_DATA_ROOT` or workspace `data/`),
and all derived outputs are written strictly under `<DATA_HOME>/replication_outputs/one_earth/`.
Zero dataset files are written inside `repository/`.
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lib.paths import DATA_HOME, OUT_BASE, REPO_ROOT, WORKSPACE_ROOT, resolve_input

import duckdb
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = WORKSPACE_ROOT or REPO_ROOT
DATA_DIR = DATA_HOME
CONFIG_DIR = (WORKSPACE_ROOT / "config") if (WORKSPACE_ROOT and (WORKSPACE_ROOT / "config").is_dir()) else (DATA_HOME / "config")
OUTPUTS_V2_DIR = (WORKSPACE_ROOT / "outputs" / "v2") if (WORKSPACE_ROOT and (WORKSPACE_ROOT / "outputs" / "v2").is_dir()) else (DATA_HOME / "v2")
OUT_DIR = OUT_BASE / "one_earth"

FBS_CSV = resolve_input("external/faostat/FoodBalanceSheets_E_All_Data_(Normalized).csv", "raw/faostat/FoodBalanceSheets_E_All_Data_(Normalized).csv", description="FAOSTAT Food Balance Sheets CSV")
PANEL_PARQUET = resolve_input("derived/analysis_panel_v2.parquet", "data/derived/analysis_panel_v2.parquet", description="analysis_panel_v2.parquet")
MASTER_PANEL = resolve_input("derived/master_global_bilateral_panel.parquet", "data/derived/master_global_bilateral_panel.parquet", description="master_global_bilateral_panel.parquet")
NE_GEOJSON = resolve_input("derived/ne_50m_admin_0_countries.geojson", "data/derived/ne_50m_admin_0_countries.geojson", description="ne_50m_admin_0_countries.geojson")
REGION_CSV = resolve_input("config/country_region_mapping.csv", "country_region_mapping.csv", description="country_region_mapping.csv")
TAXONOMY_MASTER_CSV = resolve_input("config/species_taxonomy_master.csv", "species_taxonomy_master.csv", description="species_taxonomy_master.csv")
CPI_CSV = resolve_input("config/deflators/us_cpi_u_annual.csv", "deflators/us_cpi_u_annual.csv", description="us_cpi_u_annual.csv")
EXPOSURE_CSV = resolve_input("outputs/v2/network/exposure_index_2019_2022.csv", "network/exposure_index_2019_2022.csv", description="exposure_index_2019_2022.csv")
REPL_CLAIMS_JSON = OUT_BASE / "summary" / "claims_ledger.json"
V2_CLAIMS_JSON = OUTPUTS_V2_DIR / "claims_ledger.json"
ECON_LEDGER_JSON = OUT_DIR / "econometrics" / "one_earth_econometrics_ledger.json"

SCHEMA_VERSION = "one_earth_v1_metrics"

# Non-food headings excluded from the primary aquatic-food panel (Spec)
NON_FOOD_HS92 = {"030110", "030760"}
NON_FOOD_HS_ALL = {"030110", "030111", "030119", "030760", "160558"}

EXPO_YEARS = (2019, 2020, 2021, 2022)
HUB_YEARS_5 = (2019, 2020, 2021, 2022, 2023)
VIIT_YEARS = (2000, 2024)
ENTREPOT_EXP_IMP_RATIO = 0.30

PROCESSING_HUBS_4 = ["CHN", "THA", "POL", "NLD"]
PROCESSING_HUBS_5 = ["CHN", "THA", "POL", "NLD", "VNM"]
ASIAN_HUBS_2 = ["CHN", "THA"]
EURO_HUBS_2 = ["POL", "NLD"]

VA_FORMS = {"Fillet & Meat", "Prepared / Preserved / Canned", "Smoked / Cured / Dried / Salted"}
RAW_FORMS = {"Live", "Fresh / Chilled", "Frozen"}

SIDS_ISO3 = {
    "ATG", "BHS", "BHR", "BRB", "BLZ", "CPV", "COM", "CUB", "DMA", "DOM", "FJI",
    "GRD", "GNB", "GUY", "HTI", "JAM", "KIR", "MDV", "MHL", "MUS", "FSM", "NRU",
    "PLW", "PNG", "KNA", "LCA", "VCT", "WSM", "STP", "SYC", "SGP", "SLB", "SUR",
    "TLS", "TON", "TTO", "TUV", "VUT",
    "AIA", "ABW", "BMU", "VGB", "CYM", "COK", "CUW", "PYF", "GLP", "GUM", "MTQ",
    "MSR", "NCL", "NIU", "MNP", "PRI", "SXM", "TCA", "VIR", "ASM", "BES", "WLF",
}

NE_INCOME_FALLBACK = {
    "ANT": "2. High income: nonOECD", "BES": "2. High income: nonOECD",
    "CCK": "1. High income: OECD", "CXR": "1. High income: OECD",
    "GIB": "2. High income: nonOECD", "MYT": "1. High income: OECD",
    "PUS": "1. High income: OECD", "SCG": "3. Upper middle income",
    "TKL": "3. Upper middle income", "ZA1": "3. Upper middle income",
}

# -----------------------------------------------------------------------------
# Spec: explicit geographic overrides (applied on top of config, idempotent)
# -----------------------------------------------------------------------------
PACIFIC_SIDS_MOVE = ["KIR", "MHL", "PLW", "NRU", "TUV", "COK", "PYF", "NCL", "ASM", "TKL"]
CARIBBEAN_SIDS_MOVE = ["BRB", "ATG", "GRD", "KNA", "LCA", "VCT", "PRI", "CUW"]
FALKLANDS_MOVE = ["FLK"]
NON_EU_EUROPE_MOVE = ["ALB", "BIH", "SRB", "MNE", "MKD", "LIE", "SJM"]
REGION_OVERRIDES: dict[str, str] = {}
for _c in PACIFIC_SIDS_MOVE + ["FSM", "NIU", "WLF", "MNP", "GUM", "PCN", "NFK", "WSM", "TON", "VUT", "FJI", "SLB", "PNG"]:
    REGION_OVERRIDES[_c] = "East Asia & Pacific"
for _c in CARIBBEAN_SIDS_MOVE + FALKLANDS_MOVE + ["AIA", "ABW", "VGB", "CYM", "MSR", "SXM", "TCA", "VIR", "BES", "DMA", "BHS"]:
    REGION_OVERRIDES[_c] = "Latin America & Caribbean"
for _c in NON_EU_EUROPE_MOVE + ["XKX", "SCG"]:
    REGION_OVERRIDES[_c] = "Europe (EU-27, EFTA & Other)"
MOVED_OUT_OF_SSA = PACIFIC_SIDS_MOVE + CARIBBEAN_SIDS_MOVE + FALKLANDS_MOVE + NON_EU_EUROPE_MOVE

# -----------------------------------------------------------------------------
# Spec: explicit HS12/HS17/HS22 taxonomy corrections (applied on top of config)
# -----------------------------------------------------------------------------
TAXONOMY_FIXES = {
    "030443": "Flatfish & Turbot",                     # fresh flatfish fillets (was Gilthead Seabream)
    "030485": "Other Marine & Freshwater Finfish",     # frozen toothfish fillets (was Gilthead Seabream)
    "030444": "Cod, Hake, Pollock & Whitefish",        # fresh Gadidae/Merlucciidae fillets (was European Seabass)
    "030484": "Other Marine & Freshwater Finfish",     # frozen swordfish fillets (was European Seabass)
    "030554": "Herring, Sardines & Small Pelagics",    # dried herrings/anchovies/sardines/mackerel (was Tunas)
    "160415": "Mackerel & Horse Mackerel",             # prepared/canned mackerel (was Tunas)
    "030771": "Mussels, Oysters & Bivalves",           # clams, cockles, ark shells (was Flatfish)
    "030772": "Mussels, Oysters & Bivalves",
    "030779": "Mussels, Oysters & Bivalves",
    "030270": "Other Marine & Freshwater Finfish",     # fish livers and roes (was Pangasius/Tilapia)
    "030361": "Other Marine & Freshwater Finfish",     # frozen swordfish (was Cod/Whitefish)
    "030362": "Other Marine & Freshwater Finfish",     # frozen toothfish (was Cod/Whitefish)
    "160540": "Crabs, Lobsters & Other Crustaceans",   # other prepared crustaceans (was Shrimp)
    "030367": "Cod, Hake, Pollock & Whitefish",        # frozen Alaska pollock
    "030475": "Cod, Hake, Pollock & Whitefish",        # frozen Alaska pollock fillets
    "030494": "Cod, Hake, Pollock & Whitefish",        # frozen Alaska pollock meat
    "030110": "NON-FOOD", "030111": "NON-FOOD", "030119": "NON-FOOD",
    "030760": "NON-FOOD", "160558": "NON-FOOD",
}
POLLOCK_HS6 = {"030367", "030475", "030494"}

COUNTRY_DISPLAY = {
    "CHN": "China", "THA": "Thailand", "POL": "Poland", "NLD": "Netherlands",
    "VNM": "Vietnam", "USA": "United States", "IND": "India", "NOR": "Norway",
    "ESP": "Spain", "NAM": "Namibia", "ZAF": "South Africa", "SEN": "Senegal",
    "MRT": "Mauritania", "MAR": "Morocco", "CHL": "Chile", "ARE": "United Arab Emirates",
    "SYC": "Seychelles", "BTN": "Bhutan", "ZMB": "Zambia", "FJI": "Fiji",
    "RWA": "Rwanda", "CIV": "Côte d'Ivoire", "SWE": "Sweden", "WSM": "Samoa",
    "SWZ": "Eswatini", "BHS": "Bahamas", "MAC": "Macao SAR", "LBY": "Libya",
    "BFA": "Burkina Faso", "VUT": "Vanuatu", "KNA": "St. Kitts & Nevis",
    "SLB": "Solomon Islands", "PRT": "Portugal", "DJI": "Djibouti", "ISL": "Iceland",
    "HKG": "Hong Kong SAR", "LSO": "Lesotho", "GAB": "Gabon", "MUS": "Mauritius",
    "FIN": "Finland", "CMR": "Cameroon", "GHA": "Ghana", "BRB": "Barbados",
    "COG": "Congo", "KOR": "South Korea", "MOZ": "Mozambique", "RUS": "Russia",
    "ECU": "Ecuador", "IDN": "Indonesia", "JPN": "Japan", "CAN": "Canada",
    "GBR": "United Kingdom", "DEU": "Germany", "FRA": "France", "ITA": "Italy",
    "DNK": "Denmark", "PER": "Peru", "ARG": "Argentina", "NZL": "New Zealand",
    "AUS": "Australia", "BRA": "Brazil", "MEX": "Mexico", "TUR": "Türkiye",
    "HTI": "Haiti", "LKA": "Sri Lanka", "DOM": "Dominican Rep.", "JAM": "Jamaica",
    "ATG": "Antigua & Barbuda", "GRD": "Grenada", "TON": "Tonga", "COD": "DR Congo",
    "NGA": "Nigeria", "TLS": "Timor-Leste", "LAO": "Laos", "KHM": "Cambodia",
    "LCA": "St. Lucia", "BWA": "Botswana", "GMB": "Gambia", "COM": "Comoros",
    "MYS": "Malaysia", "TTO": "Trinidad & Tobago", "CPV": "Cabo Verde", "OMN": "Oman",
    "YEM": "Yemen", "EGY": "Egypt", "IRQ": "Iraq", "BGD": "Bangladesh",
}

SP_TL_WILD = {
    "Atlantic & Pacific Salmon": 3.9,
    "Rainbow & Freshwater Trout": 3.8,
    "Flatfish & Turbot": 3.6,
    "Bluefin Tuna & Major Tunas": 4.5,
    "Herring, Sardines & Small Pelagics": 3.0,
    "Cod, Hake, Pollock & Whitefish": 4.0,
    "Mackerel & Horse Mackerel": 3.5,
    "European Seabass": 3.9,
    "Other Marine & Freshwater Finfish": 3.5,
    "Shrimp & Prawns": 2.8,
    "Crabs, Lobsters & Other Crustaceans": 2.7,
    "Mussels, Oysters & Bivalves": 2.0,
    "Squid, Cuttlefish & Octopus": 3.8,
    "Sea Cucumber, Urchins & Invertebrates": 2.2,
    "Live Aquaculture Fry & Ornamental": 3.5,
}
SP_TYPOLOGY = {
    "Atlantic & Pacific Salmon": "Predominantly Aquaculture",
    "Rainbow & Freshwater Trout": "Predominantly Aquaculture",
    "European Seabass": "Predominantly Aquaculture",
    "Shrimp & Prawns": "Predominantly Aquaculture",
    "Mussels, Oysters & Bivalves": "Predominantly Aquaculture",
    "Live Aquaculture Fry & Ornamental": "Predominantly Aquaculture",
    "Bluefin Tuna & Major Tunas": "Predominantly Marine Capture",
    "Cod, Hake, Pollock & Whitefish": "Predominantly Marine Capture",
    "Flatfish & Turbot": "Predominantly Marine Capture",
    "Herring, Sardines & Small Pelagics": "Predominantly Marine Capture",
    "Mackerel & Horse Mackerel": "Predominantly Marine Capture",
    "Crabs, Lobsters & Other Crustaceans": "Predominantly Marine Capture",
    "Squid, Cuttlefish & Octopus": "Predominantly Marine Capture",
    "Sea Cucumber, Urchins & Invertebrates": "Predominantly Marine Capture",
    "Other Marine & Freshwater Finfish": "Mixed Capture & Culture",
}
SALMON = "Atlantic & Pacific Salmon"
BIVALVES = "Mussels, Oysters & Bivalves"
PELAGIC = {"Herring, Sardines & Small Pelagics", "Mackerel & Horse Mackerel"}
TUNA = {"Bluefin Tuna & Major Tunas"}
WHITEFISH_HS92_LABEL = "Cod, Hake & Identified Whitefish (excl. HS92 uncoded pollock)"

FIG2_ERAS = {
    "1988-2000": range(1988, 2001),
    "2001-2008": range(2001, 2009),
    "2009-2019": range(2009, 2020),
    "2020-2024": range(2020, 2025),
}
CPI_PRE1995 = {1988: 118.3, 1989: 124.0, 1990: 130.7, 1991: 136.2, 1992: 140.3, 1993: 144.5, 1994: 148.2}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def lwe_factor(form: str, sp: str, bivalve_mode: str = "edible") -> float:
    """Indicative FAO live-weight-equivalent factors (Spec specification).

    whole live/fresh/frozen x1.0; fillets/meat x2.5; canned/prepared x2.0; smoked/cured/dried x1.8;
    roes/livers x1.0. Bivalves: 'edible' -> x0.20 meat-yield adjustment (primary),
    'shell' -> x1.0 shell-on live weight, 'excl' -> 0 (excluded).
    """
    if sp == BIVALVES:
        return {"edible": 0.20, "shell": 1.00, "excl": 0.0}[bivalve_mode]
    if form == "Fillet & Meat":
        return 2.50
    if form == "Prepared / Preserved / Canned":
        return 2.00
    if form == "Smoked / Cured / Dried / Salted":
        return 1.80
    return 1.00


def rename_species_hs92(sp: str) -> str:
    return WHITEFISH_HS92_LABEL if sp == "Cod, Hake, Pollock & Whitefish" else sp


def map_bloc_canonical(raw_bloc: str) -> str:
    s = str(raw_bloc).strip()
    if "Europe" in s or "EU-27" in s or "EFTA" in s:
        return "Europe (EU-27, EFTA & Other)"
    if "East Asia" in s:
        return "East Asia & Pacific"
    if "North America" in s:
        return "North America"
    if "Latin America" in s:
        return "Latin America & Caribbean"
    if "South Asia" in s:
        return "South Asia"
    if "Eurasia" in s:
        return "Eurasia & Post-Soviet"
    if "Middle East" in s or "MENA" in s:
        return "Middle East & North Africa"
    if "Sub-Saharan Africa" in s:
        return "Sub-Saharan Africa"
    return "Other / Oceanic Territories"


def collapse_income_4(raw_inc: str | None) -> str:
    if raw_inc in ("1. High income: OECD", "2. High income: nonOECD"):
        return "High Income"
    if raw_inc == "3. Upper middle income":
        return "Upper-Middle Income"
    if raw_inc == "4. Lower middle income":
        return "Lower-Middle Income"
    if raw_inc == "5. Low income":
        return "Low Income"
    return "Unclassified"


def load_income_and_region_maps() -> tuple[dict[str, str], pd.DataFrame, dict[str, str], dict]:
    ne = gpd.read_file(NE_GEOJSON)
    iso_inc: dict[str, str] = {}
    iso_name: dict[str, str] = {}
    for _, r in ne.iterrows():
        for col in ("ISO_A3", "ADM0_A3", "WB_A3"):
            code = str(r[col]).upper()
            if len(code) == 3 and code != "-99":
                iso_inc.setdefault(code, str(r["INCOME_GRP"]))
                iso_name.setdefault(code, str(r["NAME"]))
    for k, v in NE_INCOME_FALLBACK.items():
        iso_inc.setdefault(k, v)

    reg = pd.read_csv(REGION_CSV)[["ISO3", "Country_Name", "Geopolitical_Bloc"]].drop_duplicates("ISO3")
    reg["ISO3"] = reg["ISO3"].astype(str).str.strip()
    reg["Bloc_Config"] = reg["Geopolitical_Bloc"].map(map_bloc_canonical)
    reg["Bloc_Canon"] = [REGION_OVERRIDES.get(i, b) for i, b in zip(reg["ISO3"], reg["Bloc_Config"])]
    missing = [c for c in REGION_OVERRIDES if c not in set(reg["ISO3"])]
    if missing:
        reg = pd.concat([reg, pd.DataFrame({"ISO3": missing, "Country_Name": missing, "Geopolitical_Bloc": "", "Bloc_Config": "",
                                            "Bloc_Canon": [REGION_OVERRIDES[c] for c in missing]})], ignore_index=True)
    changed = reg[(reg["Bloc_Config"] != reg["Bloc_Canon"]) & (reg["Bloc_Config"] != "")]
    region_log = {
        "overrides_defined": len(REGION_OVERRIDES),
        "overrides_differing_from_config_csv": changed[["ISO3", "Bloc_Config", "Bloc_Canon"]].to_dict(orient="records"),
        "moved_out_of_ssa_spec_list": MOVED_OUT_OF_SSA,
        "residual_in_ssa_from_spec_list": sorted(set(reg.loc[reg["Bloc_Canon"] == "Sub-Saharan Africa", "ISO3"]) & set(MOVED_OUT_OF_SSA)),
    }
    for _, r in reg.iterrows():
        iso_name.setdefault(str(r["ISO3"]), str(r["Country_Name"]))
    iso_name.update(COUNTRY_DISPLAY)
    return iso_inc, reg[["ISO3", "Bloc_Canon"]], iso_name, region_log


def load_fixed_master_taxonomy() -> tuple[dict[str, str], dict]:
    tax = pd.read_csv(TAXONOMY_MASTER_CSV, dtype={"HS6_Code": str})
    tax["HS6_Code"] = tax["HS6_Code"].str.zfill(6)
    cfg = dict(zip(tax["HS6_Code"], tax["Species_Group"]))
    fixed = dict(cfg)
    diffs = []
    for code, sp in TAXONOMY_FIXES.items():
        prev = cfg.get(code)
        new_sp = "NON-FOOD" if sp == "NON-FOOD" else sp
        if prev is not None and not (sp == "NON-FOOD" and "Non-" in str(prev)) and prev != new_sp:
            diffs.append({"HS6": code, "config": prev, "fixed": new_sp})
        fixed[code] = new_sp
    for code, sp in list(fixed.items()):
        if "Excluded" in str(sp) or "Non-Food" in str(sp) or "Non-Aquatic" in str(sp):
            fixed[code] = "NON-FOOD"
    log = {
        "n_codes": len(fixed),
        "n_fixes_defined": len(TAXONOMY_FIXES),
        "fixes_differing_from_config_csv": diffs,
        "non_food_codes": sorted(c for c, s in fixed.items() if s == "NON-FOOD"),
        "pollock_codes_in_whitefish": sorted(c for c in POLLOCK_HS6 if fixed.get(c) == "Cod, Hake, Pollock & Whitefish"),
    }
    return fixed, log


def load_land_neighbors() -> dict[str, set[str]]:
    ne = gpd.read_file(NE_GEOJSON)[["ISO_A3", "ADM0_A3", "geometry"]].copy()
    ne["ISO"] = [a if (len(str(a)) == 3 and str(a) != "-99") else b for a, b in zip(ne["ISO_A3"], ne["ADM0_A3"])]
    ne = ne.to_crs(3857)
    ne["geometry"] = ne.geometry.buffer(2000)  # 2 km tolerance for 1:50m boundary gaps
    j = gpd.sjoin(ne[["ISO", "geometry"]], ne[["ISO", "geometry"]], predicate="intersects")
    nb: dict[str, set[str]] = {}
    for a, b in zip(j["ISO_left"], j["ISO_right"]):
        if a != b:
            nb.setdefault(a, set()).add(b)
    # Remove overseas-department artefacts (French Guiana inside FRA multipolygon)
    for x, y in (("FRA", "BRA"), ("FRA", "SUR")):
        nb.get(x, set()).discard(y)
        nb.get(y, set()).discard(x)
    return nb


def load_cpi() -> dict[int, float]:
    cpi = pd.read_csv(CPI_CSV)
    m = dict(zip(cpi["year"].astype(int), cpi["cpi_u"].astype(float)))
    for k, v in CPI_PRE1995.items():
        m.setdefault(k, v)
    return m


# -----------------------------------------------------------------------------
# 0. EDIBLE 99-CODE YEARLY TOTALS + LWE SENSITIVITY (Spec & Spec)
# -----------------------------------------------------------------------------
def compute_edible_yearly_and_lwe(ap_all: pd.DataFrame, ap_ed: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    real101 = ap_all.groupby("Year")["Value_Real_USD"].sum()
    for yr, sub in ap_ed.groupby("Year"):
        sq = sub[sub["Has_Qty"]]
        sq_nb = sq[sq["Species_Group"] != BIVALVES]
        real = float(sub["Value_Real_USD"].sum())
        q = float(sq["Quantity_t"].sum())
        rows.append({
            "Year": int(yr),
            "Value_nom_bn": float(sub["Value_USD"].sum()) / 1e9,
            "Value_real2015_bn": real / 1e9,
            "Value_real2015_101codes_bn": float(real101.loc[yr]) / 1e9,
            "NonFood_Excluded_Pct": 100.0 * (float(real101.loc[yr]) - real) / float(real101.loc[yr]),
            "Net_Product_Weight_Mt": q / 1e6,
            "Net_Product_Weight_ExclBivalves_Mt": float(sq_nb["Quantity_t"].sum()) / 1e6,
            "Indicative_LWE_Mt": float(sq["Q_LWE"].sum()) / 1e6,
            "Indicative_LWE_BivAdj_Mt": float(sq["Q_LWE"].sum()) / 1e6,
            "Indicative_LWE_ShellOn_Mt": float(sq["Q_LWE_shell"].sum()) / 1e6,
            "Indicative_LWE_ExclBivalves_Mt": float(sq["Q_LWE_excl"].sum()) / 1e6,
            "Valid_Weight_Val_Coverage_Pct": 100.0 * float(sq["Value_USD"].sum()) / float(sub["Value_USD"].sum()),
            "Real_UV_2015_USD_per_kg": float(sq["Value_Real_USD"].sum()) / (q * 1000.0),
            "Nominal_UV_USD_per_kg": float(sq["Value_USD"].sum()) / (q * 1000.0),
            "Real_UV_LWE_2015_USD_per_kg": float(sq["Value_Real_USD"].sum()) / (float(sq["Q_LWE"].sum()) * 1000.0),
            "Real_UV_LWE_ExclBiv_2015_USD_per_kg": float(sq_nb["Value_Real_USD"].sum()) / (float(sq_nb["Q_LWE_excl"].sum()) * 1000.0),
            "N_Exporters": int(sub["Exporter_ISO3"].nunique()),
            "N_Importers": int(sub["Importer_ISO3"].nunique()),
        })
    yt = pd.DataFrame(rows).sort_values("Year").reset_index(drop=True)
    y = yt.set_index("Year")

    def g(col, a=1996, b=2023):
        return round(100.0 * (float(y.loc[b, col]) / float(y.loc[a, col]) - 1.0), 1)

    def v(col, yr):
        return round(float(y.loc[yr, col]), 2)

    pk = {c: int(y[c].idxmax()) for c in ("Value_real2015_bn", "Net_Product_Weight_Mt", "Indicative_LWE_Mt")}
    summary = {
        "edible_hs92_codes": int(ap_ed["HS92_Code"].nunique()),
        "excluded_non_food_codes": sorted(NON_FOOD_HS92),
        "non_food_2023_share_pct": round(float(y.loc[2023, "NonFood_Excluded_Pct"]), 3),
        "non_food_mean_share_pct_1995_2024": round(float(yt["NonFood_Excluded_Pct"].mean()), 3),
        "nominal_1996_bn": v("Value_nom_bn", 1996), "nominal_2023_bn": v("Value_nom_bn", 2023), "nominal_2024_bn": v("Value_nom_bn", 2024),
        "nominal_growth_1996_2023_pct": g("Value_nom_bn"),
        "real2015_1996_bn": v("Value_real2015_bn", 1996), "real2015_2023_bn": v("Value_real2015_bn", 2023), "real2015_2024_bn": v("Value_real2015_bn", 2024),
        "real_growth_1996_2023_pct": g("Value_real2015_bn"),
        "peak_real_year": pk["Value_real2015_bn"], "peak_real2015_bn": v("Value_real2015_bn", pk["Value_real2015_bn"]),
        "net_weight_1996_Mt": v("Net_Product_Weight_Mt", 1996), "net_weight_2023_Mt": v("Net_Product_Weight_Mt", 2023), "net_weight_2024_Mt": v("Net_Product_Weight_Mt", 2024),
        "net_weight_growth_1996_2023_pct": g("Net_Product_Weight_Mt"),
        "peak_net_weight_year": pk["Net_Product_Weight_Mt"], "peak_net_weight_Mt": v("Net_Product_Weight_Mt", pk["Net_Product_Weight_Mt"]),
        "net_weight_excl_bivalves_growth_1996_2023_pct": g("Net_Product_Weight_ExclBivalves_Mt"),
        "lwe_definition": "Indicative LWE: whole live/fresh/frozen x1.0, fillets/meat x2.5, canned/prepared x2.0, smoked/cured/dried x1.8, roes x1.0; bivalves x0.20 meat-yield (primary)",
        "lwe_1996_Mt": v("Indicative_LWE_Mt", 1996), "lwe_2023_Mt": v("Indicative_LWE_Mt", 2023), "lwe_2024_Mt": v("Indicative_LWE_Mt", 2024),
        "lwe_growth_1996_2023_pct": g("Indicative_LWE_Mt"),
        "peak_lwe_year": pk["Indicative_LWE_Mt"], "peak_lwe_Mt": v("Indicative_LWE_Mt", pk["Indicative_LWE_Mt"]),
        "lwe_shell_on_1996_Mt": v("Indicative_LWE_ShellOn_Mt", 1996), "lwe_shell_on_2023_Mt": v("Indicative_LWE_ShellOn_Mt", 2023),
        "lwe_shell_on_growth_1996_2023_pct": g("Indicative_LWE_ShellOn_Mt"),
        "lwe_excl_bivalves_1996_Mt": v("Indicative_LWE_ExclBivalves_Mt", 1996), "lwe_excl_bivalves_2023_Mt": v("Indicative_LWE_ExclBivalves_Mt", 2023),
        "lwe_excl_bivalves_growth_1996_2023_pct": g("Indicative_LWE_ExclBivalves_Mt"),
        "real_uv_1996_usd_per_kg": v("Real_UV_2015_USD_per_kg", 1996), "real_uv_2023_usd_per_kg": v("Real_UV_2015_USD_per_kg", 2023),
        "real_uv_2024_usd_per_kg": v("Real_UV_2015_USD_per_kg", 2024),
        "real_uv_growth_1996_2023_pct": g("Real_UV_2015_USD_per_kg"),
        "real_uv_lwe_1996_usd_per_kg": v("Real_UV_LWE_2015_USD_per_kg", 1996), "real_uv_lwe_2023_usd_per_kg": v("Real_UV_LWE_2015_USD_per_kg", 2023),
        "real_uv_lwe_growth_1996_2023_pct": g("Real_UV_LWE_2015_USD_per_kg"),
        "real_uv_lwe_excl_biv_growth_1996_2023_pct": g("Real_UV_LWE_ExclBiv_2015_USD_per_kg"),
        "valid_weight_val_cov_min_pct": round(float(yt["Valid_Weight_Val_Coverage_Pct"].min()), 2),
        "valid_weight_val_cov_max_pct": round(float(yt["Valid_Weight_Val_Coverage_Pct"].max()), 2),
        "n_jurisdictions_all_years": int(len(set(ap_ed["Exporter_ISO3"]) | set(ap_ed["Importer_ISO3"]))),
        "n_exporters_2023": int(y.loc[2023, "N_Exporters"]),
        "n_importers_2023": int(y.loc[2023, "N_Importers"]),
    }
    return yt, summary


# -----------------------------------------------------------------------------
# 1. ANNUAL HS6 GREENAWAY-HINE-MILNER HIIT / VIIT ON BACI FOB (Spec)
# -----------------------------------------------------------------------------
def _match_unordered(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Each unordered pair {A, B} (A < B) matched once per (Year, keys)."""
    base = ["Year", "Exporter_ISO3", "Importer_ISO3"] + keys
    a = df.groupby(base, as_index=False)[["Value_USD", "Value_Real_USD", "Quantity_t"]].sum()
    fwd = a[a["Exporter_ISO3"] < a["Importer_ISO3"]].rename(columns={
        "Exporter_ISO3": "A", "Importer_ISO3": "B", "Value_USD": "V_AB", "Value_Real_USD": "VR_AB", "Quantity_t": "Q_AB"})
    rev = a[a["Exporter_ISO3"] > a["Importer_ISO3"]].rename(columns={
        "Importer_ISO3": "A", "Exporter_ISO3": "B", "Value_USD": "V_BA", "Value_Real_USD": "VR_BA", "Quantity_t": "Q_BA"})
    m = fwd.merge(rev, on=["Year", "A", "B"] + keys, how="inner")
    m = m[(m["Q_AB"] > 0) & (m["Q_BA"] > 0) & (m["V_AB"] > 0) & (m["V_BA"] > 0)].copy()
    m["TwoWay_Real"] = 2.0 * np.minimum(m["VR_AB"], m["VR_BA"])
    m["TwoWay_Nom"] = 2.0 * np.minimum(m["V_AB"], m["V_BA"])
    m["Gross_Real"] = m["VR_AB"] + m["VR_BA"]
    m["UV_AB"] = m["V_AB"] / (m["Q_AB"] * 1000.0)
    m["UV_BA"] = m["V_BA"] / (m["Q_BA"] * 1000.0)
    m["R_AB"] = m["UV_AB"] / m["UV_BA"]
    return m


def _classify(m: pd.DataFrame, hic: set[str], alpha: float = 0.15) -> pd.DataFrame:
    """GHM classification. Orientation: HIC partner's perspective for North-South pairs
    (VIIT-High = HIC exports the higher-UV variety); alphabetical for same-tier pairs."""
    a_h = m["A"].isin(hic).to_numpy()
    b_h = m["B"].isin(hic).to_numpy()
    r = m["R_AB"].to_numpy()
    r_or = np.where(b_h & ~a_h, 1.0 / r, r)
    same = a_h == b_h
    hiit = (r_or >= 1.0 - alpha) & (r_or <= 1.0 + alpha)
    m = m.copy()
    m["Class"] = np.select(
        [hiit, (~hiit) & same, (~hiit) & (r_or > 1.0 + alpha), (~hiit) & (r_or < 1.0 - alpha)],
        ["HIIT", "VIIT_SameTier", "VIIT_High_NS", "VIIT_Low_NS"], default="HIIT")
    m["HIIT_FF"] = (r >= 1.0 / (1.0 + alpha)) & (r <= 1.0 + alpha)  # Fontagné-Freudenberg symmetric
    m["HIIT_25"] = (r_or >= 0.75) & (r_or <= 1.25)
    return m


def _viit_shares(m: pd.DataFrame, w: str = "TwoWay_Real") -> dict:
    tot = float(m[w].sum())
    if tot <= 0:
        return {}
    by = m.groupby("Class")[w].sum()
    out = {
        "n_pair_obs": int(len(m)),
        "two_way_real2015_usd_bn": round(tot / 1e9, 3),
        "hiit_pct": round(100.0 * float(by.get("HIIT", 0.0)) / tot, 2),
        "viit_pct": round(100.0 * (tot - float(by.get("HIIT", 0.0))) / tot, 2),
        "viit_high_ns_pct": round(100.0 * float(by.get("VIIT_High_NS", 0.0)) / tot, 2),
        "viit_low_ns_pct": round(100.0 * float(by.get("VIIT_Low_NS", 0.0)) / tot, 2),
        "viit_same_tier_pct": round(100.0 * float(by.get("VIIT_SameTier", 0.0)) / tot, 2),
        "viit_pct_ff_symmetric": round(100.0 * float(m.loc[~m["HIIT_FF"], w].sum()) / tot, 2),
        "viit_pct_alpha25": round(100.0 * float(m.loc[~m["HIIT_25"], w].sum()) / tot, 2),
    }
    if "Gross_Real" in m:
        out["gl_index_matched_pct"] = round(100.0 * tot / float(m["Gross_Real"].sum()), 2)
    return out


def compute_viit_annual_hs6(ap_all: pd.DataFrame, ap_ed: pd.DataFrame, iso_inc: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    hic = {c for c, v in iso_inc.items() if collapse_income_4(v) == "High Income"}
    y0, y1 = VIIT_YEARS
    ed = ap_ed[ap_ed["Year"].between(y0, y1) & ap_ed["Has_Qty"]].copy()
    ed["Species_Clean"] = ed["Species_Group"].map(rename_species_hs92)
    tot_trade_real = float(ap_ed[ap_ed["Year"].between(y0, y1)]["Value_Real_USD"].sum())

    m = _classify(_match_unordered(ed, ["HS92_Code", "Species_Clean", "Processing_Form"]), hic)
    dup = int(m.duplicated(["Year", "A", "B", "HS92_Code"]).sum())
    m_thr = m[(m["V_AB"] > 1e4) & (m["V_BA"] > 1e4) & (m["Q_AB"] > 1.0) & (m["Q_BA"] > 1.0)]

    all101 = ap_all[ap_all["Year"].between(y0, y1) & ap_all["Has_Qty"]].copy()
    all101["Species_Clean"] = all101["Species_Group"].map(rename_species_hs92)
    m101 = _classify(_match_unordered(all101, ["HS92_Code"]), hic)

    m_sf = _classify(_match_unordered(ed, ["Species_Clean", "Processing_Form"]), hic)
    m_sg = _classify(_match_unordered(ed, ["Species_Clean"]), hic)

    # Legacy-style replication (25-yr nominal pooling, species group, both orientations => double count)
    pool = ed.groupby(["Species_Clean", "Exporter_ISO3", "Importer_ISO3"], as_index=False)[["Value_USD", "Quantity_t"]].sum()
    rv = pool.rename(columns={"Exporter_ISO3": "Importer_ISO3", "Importer_ISO3": "Exporter_ISO3", "Value_USD": "V_rev", "Quantity_t": "Q_rev"})
    lp = pool.merge(rv, on=["Species_Clean", "Exporter_ISO3", "Importer_ISO3"], how="inner")
    lp = lp[(lp["Quantity_t"] > 0) & (lp["Q_rev"] > 0)]
    lp_ov = 2.0 * np.minimum(lp["Value_USD"], lp["V_rev"])
    lp_r = (lp["Value_USD"] / lp["Quantity_t"]) / (lp["V_rev"] / lp["Q_rev"])
    legacy = {
        "method": "Legacy replication: 2000-2024 nominal pooling, species-group, ordered pairs (each pair counted twice)",
        "two_way_nominal_usd_bn": round(float(lp_ov.sum()) / 1e9, 2),
        "viit_pct": round(100.0 * float(lp_ov[(lp_r < 0.85) | (lp_r > 1.15)].sum()) / float(lp_ov.sum()), 2),
        "viit_high_pct": round(100.0 * float(lp_ov[lp_r > 1.15].sum()) / float(lp_ov.sum()), 2),
        "viit_low_pct": round(100.0 * float(lp_ov[lp_r < 0.85].sum()) / float(lp_ov.sum()), 2),
    }

    rows = []

    def add(dim, key, sub, window=f"{y0}-{y1}"):
        s = _viit_shares(sub)
        if s:
            rows.append({"Dimension": dim, "Key": key, "Window": window, **s})

    add("Total", "Primary annual HS6 (99 edible codes, UV filter [0.10,500])", m)
    add("Total", "Threshold >$10k & >1 t each way", m_thr)
    add("Total", "Full 101-code panel (incl. non-food 030110/030760)", m101)
    add("Total", "Annual (Species_Group x Processing_Form) product definition", m_sf)
    add("Total", "Annual Species_Group cross-form product definition", m_sg)
    for yr, sub in m.groupby("Year"):
        add("Year", str(int(yr)), sub, str(int(yr)))
    for sp, sub in m.groupby("Species_Clean"):
        add("Species_Group", sp, sub)
    for f, sub in m.groupby("Processing_Form"):
        add("Processing_Form", f, sub)
    for (sp, f), sub in m_sf.groupby(["Species_Clean", "Processing_Form"]):
        add("Species_x_Form_Annual", f"{sp} | {f}", sub)
    for sp, sub in m_sf.groupby("Species_Clean"):
        add("Species_Group_SxF_Aggregated", sp, sub)
    viit_df = pd.DataFrame(rows)

    # Back-compatible species table (figure script schema)
    sp_df = viit_df[viit_df["Dimension"] == "Species_Group"].copy()
    sp_tab = pd.DataFrame({
        "Species_Group": sp_df["Key"],
        "Total_TwoWay_Real_USD_M": (sp_df["two_way_real2015_usd_bn"] * 1e3).round(2),
        "HIIT_Real_USD_M": (sp_df["two_way_real2015_usd_bn"] * 1e3 * sp_df["hiit_pct"] / 100.0).round(2),
        "VIIT_Real_USD_M": (sp_df["two_way_real2015_usd_bn"] * 1e3 * sp_df["viit_pct"] / 100.0).round(2),
        "HIIT_Share_15_Pct": sp_df["hiit_pct"],
        "VIIT_Share_15_Pct": sp_df["viit_pct"],
        "VIIT_Share_25_Pct": sp_df["viit_pct_alpha25"],
        "VIIT_High_NS_Pct": sp_df["viit_high_ns_pct"],
        "VIIT_Low_NS_Pct": sp_df["viit_low_ns_pct"],
        "VIIT_SameTier_Pct": sp_df["viit_same_tier_pct"],
        "N_Matched_Pair_Years": sp_df["n_pair_obs"],
    }).sort_values("Total_TwoWay_Real_USD_M", ascending=False).reset_index(drop=True)

    # Country-perspective directional asymmetry (each country's own view; not summed globally)
    side_a = m[["A", "TwoWay_Real", "UV_AB", "UV_BA"]].rename(columns={"A": "ISO3", "UV_AB": "UV_X", "UV_BA": "UV_M"})
    side_b = m[["B", "TwoWay_Real", "UV_BA", "UV_AB"]].rename(columns={"B": "ISO3", "UV_BA": "UV_X", "UV_AB": "UV_M"})
    d = pd.concat([side_a, side_b], ignore_index=True)
    rr = d["UV_X"] / d["UV_M"]
    d["Class"] = np.select([(rr >= 0.85) & (rr <= 1.15), rr > 1.15], ["HIIT", "VIIT_High"], default="VIIT_Low")
    d["Overlap"] = 0.5 * d["TwoWay_Real"]
    focus = ["CHN", "NOR", "POL", "NLD", "THA", "VNM", "USA", "JPN", "ESP", "FRA", "DEU", "DNK", "CAN", "GBR", "RUS", "IND", "ECU", "CHL"]
    pc = d[d["ISO3"].isin(focus)].groupby(["ISO3", "Class"])["Overlap"].sum().unstack(fill_value=0.0)
    for c in ("HIIT", "VIIT_High", "VIIT_Low"):
        if c not in pc:
            pc[c] = 0.0
    tc = pc["HIIT"] + pc["VIIT_High"] + pc["VIIT_Low"]
    pc["Total_Overlap_Real_USD_B"] = (tc / 1e9).round(2)
    pc["HIIT_Pct"] = (100.0 * pc["HIIT"] / tc).round(2)
    pc["VIIT_High_Pct"] = (100.0 * pc["VIIT_High"] / tc).round(2)
    pc["VIIT_Low_Pct"] = (100.0 * pc["VIIT_Low"] / tc).round(2)
    pc["Net_Quality_Tilt_pp"] = (pc["VIIT_High_Pct"] - pc["VIIT_Low_Pct"]).round(2)
    pc = pc.reset_index().sort_values("Total_Overlap_Real_USD_B", ascending=False)[
        ["ISO3", "HIIT", "VIIT_High", "VIIT_Low", "Total_Overlap_Real_USD_B", "HIIT_Pct", "VIIT_High_Pct", "VIIT_Low_Pct", "Net_Quality_Tilt_pp"]]

    prim = _viit_shares(m)
    summary = {
        "method": ("Greenaway-Hine-Milner (1995) on mirror-harmonised BACI HS92 FOB, annual HS6, 2000-2024; "
                   "each unordered pair {i,j} matched once per (year, hs6); UV filter [0.10,500] USD/kg; "
                   "overlap 2*min(X_ij, X_ji) in constant 2015 USD; HIIT if UV ratio in [0.85,1.15]; "
                   "VIIT-High/Low oriented from the high-income partner for North-South pairs"),
        "primary": prim,
        "threshold_10k_1t": _viit_shares(m_thr),
        "full_101_codes": _viit_shares(m101),
        "delta_99_vs_101_viit_pp": round(prim["viit_pct"] - _viit_shares(m101)["viit_pct"], 3),
        "annual_species_x_form_product_definition": _viit_shares(m_sf),
        "annual_species_group_cross_form": _viit_shares(m_sg),
        "matched_two_way_share_of_total_trade_pct": round(100.0 * float(m["TwoWay_Real"].sum()) / tot_trade_real, 2),
        "total_trade_real2015_usd_bn_2000_2024": round(tot_trade_real / 1e9, 2),
        "legacy_pooled_replication": legacy,
        "duplicate_pair_year_hs6_rows": dup,
        "annual_viit_pct_min": float(viit_df.loc[viit_df["Dimension"] == "Year", "viit_pct"].min()),
        "annual_viit_pct_max": float(viit_df.loc[viit_df["Dimension"] == "Year", "viit_pct"].max()),
        "by_species_group": sp_tab.to_dict(orient="records"),
        "hub_directional_asymmetry": pc.round(2).to_dict(orient="records"),
    }
    return viit_df, sp_tab, pc, summary


# -----------------------------------------------------------------------------
# 2. HS17/HS22 EXPORT-HHI VALIDATION INCL. ALASKA POLLOCK (Spec)
# -----------------------------------------------------------------------------
def compute_hs17_22_hhi_validation(fixed_tax: dict[str, str], hhi_hs92: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mp = pd.read_parquet(MASTER_PANEL, columns=["Year", "Trade_Flow", "Reporter_ISO3", "Partner_ISO3", "classificationCode", "HS6_Code", "Trade_Value_USD"])
    mp = mp[mp["Year"].between(2018, 2024) & mp["classificationCode"].isin(["H5", "H6"])].copy()
    mp["HS6_Code"] = mp["HS6_Code"].astype(str).str.zfill(6)
    mp["Sp"] = mp["HS6_Code"].map(fixed_tax)
    mp = mp[mp["Sp"].notna() & (mp["Sp"] != "NON-FOOD")]
    mp.loc[mp["Sp"] == "Cod, Hake, Pollock & Whitefish", "Sp"] = "Cod, Hake & Pollock incl. Alaska pollock (HS17/22)"
    wf = mp[(mp["Sp"] == "Cod, Hake & Pollock incl. Alaska pollock (HS17/22)") & (~mp["HS6_Code"].isin(POLLOCK_HS6))].copy()
    wf["Sp"] = "Cod, Hake & Whitefish excl. Alaska pollock (HS17/22)"
    pol = mp[mp["HS6_Code"].isin(POLLOCK_HS6)].copy()
    pol["Sp"] = "Alaska pollock only (030367/030475/030494)"
    mp = pd.concat([mp, wf, pol], ignore_index=True)
    targets = ["Atlantic & Pacific Salmon", "Shrimp & Prawns", "European Seabass",
               "Cod, Hake & Pollock incl. Alaska pollock (HS17/22)",
               "Cod, Hake & Whitefish excl. Alaska pollock (HS17/22)",
               "Alaska pollock only (030367/030475/030494)"]
    rows = []
    for basis, flow, exp_col in (("Reporter exports", "Export", "Reporter_ISO3"), ("Partner mirror imports", "Import", "Partner_ISO3")):
        s = mp[mp["Trade_Flow"] == flow]
        for (yr, sp), grp in s[s["Sp"].isin(targets)].groupby(["Year", "Sp"]):
            be = grp.groupby(exp_col)["Trade_Value_USD"].sum()
            be = be[be > 0]
            tot = float(be.sum())
            rows.append({"Basis": basis, "Year": int(yr), "Species_Group": sp,
                         "Export_HHI": round(10000.0 * float(((be / tot) ** 2).sum()), 1) if tot > 0 else np.nan,
                         "Nominal_USD_bn": round(tot / 1e9, 3), "Top_Exporter": str(be.idxmax()) if tot > 0 else "",
                         "Top_Exporter_Share_Pct": round(100.0 * float(be.max()) / tot, 2) if tot > 0 else np.nan})
    val = pd.DataFrame(rows)
    hs92 = hhi_hs92[hhi_hs92["Year"].between(2018, 2024)]
    comp = {}
    for sp_ct, sp_92 in (("Atlantic & Pacific Salmon", "Atlantic & Pacific Salmon"), ("Shrimp & Prawns", "Shrimp & Prawns"),
                         ("European Seabass", "European Seabass"),
                         ("Cod, Hake & Pollock incl. Alaska pollock (HS17/22)", WHITEFISH_HS92_LABEL)):
        a = val[(val["Basis"] == "Reporter exports") & (val["Species_Group"] == sp_ct)].set_index("Year")["Export_HHI"]
        b = hs92[hs92["Species_Group"] == sp_92].set_index("Year")["Export_HHI"]
        yrs = sorted(set(a.index) & set(b.index))
        comp[sp_ct] = {
            "hs17_22_hhi_2018": float(a.get(2018, np.nan)), "hs17_22_hhi_2023": float(a.get(2023, np.nan)),
            "hs92_baci_hhi_2018": float(b.get(2018, np.nan)), "hs92_baci_hhi_2023": float(b.get(2023, np.nan)),
            "hs17_22_change_2018_2023_pct": round(100.0 * (float(a.get(2023)) / float(a.get(2018)) - 1.0), 1) if 2018 in a and 2023 in a else None,
            "hs92_change_2018_2023_pct": round(100.0 * (float(b.get(2023)) / float(b.get(2018)) - 1.0), 1) if 2018 in b and 2023 in b else None,
            "spearman_year_rank_corr": round(float(stats.spearmanr(a.loc[yrs], b.loc[yrs])[0]), 3) if len(yrs) >= 4 else None,
        }
    rep = val[(val["Basis"] == "Reporter exports") & (val["Year"] == 2023)].set_index("Species_Group")["Export_HHI"].to_dict()
    mir = val[(val["Basis"] == "Partner mirror imports") & (val["Year"] == 2023)].set_index("Species_Group")["Export_HHI"].to_dict()
    mir_comp = {}
    for sp_ct in targets:
        a = val[(val["Basis"] == "Partner mirror imports") & (val["Species_Group"] == sp_ct)].set_index("Year")["Export_HHI"]
        mir_comp[sp_ct] = {
            "hhi_2018": float(a.get(2018, np.nan)),
            "hhi_2023": float(a.get(2023, np.nan)),
            "hhi_2024": float(a.get(2024, np.nan)),
            "change_2018_2023_pct": round(100.0 * (float(a.get(2023)) / float(a.get(2018)) - 1.0), 1) if 2018 in a and 2023 in a else None,
        }
    return val, {
        "note": "Partner mirror imports retain Russia in 2022-2024 despite Russia's customs reporting suspension.",
        "hs17_22_2023_reporter_export_hhi": rep,
        "hs17_22_2023_partner_mirror_hhi": mir,
        "hs17_22_partner_mirror_2018_2024": mir_comp,
        "hs92_vs_hs17_22_comparison": comp,
    }


# -----------------------------------------------------------------------------
# 3. EXPOSURE INDEX — NET-IMPORT PRIMARY + RULE-BASED ENTREPOTS (Spec)
# -----------------------------------------------------------------------------
def compute_population_exposure_upgraded(ap_ed: pd.DataFrame, iso_inc: dict[str, str], reg_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    exp_v2 = pd.read_csv(EXPOSURE_CSV)
    assert len(exp_v2) == 175
    p4 = ap_ed[ap_ed["Year"].isin(EXPO_YEARS)]
    p4q = p4[p4["Has_Qty"]]

    def _calc_hhi(frame: pd.DataFrame, col: str) -> pd.Series:
        dy = frame.groupby(["Importer_ISO3", "Exporter_ISO3"])[col].sum()
        return ((dy / dy.groupby(level=0).transform("sum")) ** 2).groupby(level=0).sum()

    conc_val = _calc_hhi(p4, "Value_Real_USD").rename("Conc_ed99")
    conc_qty = _calc_hhi(p4q, "Quantity_t").rename("Conc_qty_ed99")
    conc_lwe = _calc_hhi(p4q, "Q_LWE").rename("Conc_lwe_ed99")
    imp_mean = (p4.groupby("Importer_ISO3")["Value_USD"].sum() / len(EXPO_YEARS)).rename("Imports_ed99")
    exp_mean_baci = (p4.groupby("Exporter_ISO3")["Value_USD"].sum() / len(EXPO_YEARS)).rename("Exports_ed99")

    con = duckdb.connect()
    q = f"""
        SELECT REPLACE("Area Code (M49)", '''', '') AS m49, Area,
               CAST("Item Code" AS INT) AS item, CAST("Element Code" AS INT) AS el,
               CAST(Year AS INT) AS year, TRY_CAST(Value AS DOUBLE) AS v
        FROM read_csv('{FBS_CSV}', all_varchar=true)
        WHERE (("Item Code" = '2501' AND "Element Code" = '511')
            OR ("Item Code" IN ('2960', '2941', '2901')
                AND "Element Code" IN ('674', '671', '684', '5611', '5911', '5301', '5511', '645')))
        AND CAST(Year AS INT) BETWEEN {min(EXPO_YEARS)} AND {max(EXPO_YEARS)}
    """
    f = con.execute(q).df()
    f = f[f["m49"].str.fullmatch(r"\d{3}")].copy()
    f["m49"] = f["m49"].astype(int)
    f = f[f["m49"] < 900]
    w = f.pivot_table(index=["m49", "Area", "year"], columns=["item", "el"], values="v").groupby(level=["m49", "Area"]).mean()
    fbs_ext = pd.DataFrame({
        "Population_M": w[(2501, 511)] / 1000.0,
        "Fish_Protein_g_cap_day": w[(2960, 674)],
        "Animal_Protein_g_cap_day": w[(2941, 674)],
        "Total_Protein_g_cap_day": w[(2901, 674)],
        "Fish_Protein_t_yr": w[(2960, 671)],
        "Fish_Fat_g_cap_day": w[(2960, 684)],
        "Fish_Food_kg_cap_yr": w[(2960, 645)],
        "FAO_Prod_kt": w[(2960, 5511)].fillna(0.0),
        "FAO_Imp_kt": w[(2960, 5611)].fillna(0.0),
        "FAO_Exp_kt": w[(2960, 5911)].fillna(0.0),
        "FAO_DomSup_kt": w[(2960, 5301)],
    }).reset_index()

    df = exp_v2[["m49", "Area", "ISO3", "Dep", "Dep_net", "Nut"]].merge(fbs_ext, on=["m49", "Area"], how="left")
    for s in (conc_val, conc_qty, conc_lwe, imp_mean, exp_mean_baci):
        df = df.merge(s, left_on="ISO3", right_index=True, how="left")
    df = df.merge(reg_df, on="ISO3", how="left")
    df["Geopolitical_Bloc"] = df["Bloc_Canon"].fillna("Other / Oceanic Territories")
    df = df.drop(columns=["Bloc_Canon"])
    df["Conc"], df["Conc_qty"], df["Conc_lwe"] = df["Conc_ed99"], df["Conc_qty_ed99"], df["Conc_lwe_ed99"]
    df["Imports_USD_Mean_2019_2022"] = df["Imports_ed99"]
    df["Exp_Imp_Ratio_FAO"] = np.where(df["FAO_Imp_kt"] > 0, df["FAO_Exp_kt"] / df["FAO_Imp_kt"], np.nan)
    df["Exp_Imp_Ratio_BACI_Value"] = np.where(df["Imports_ed99"] > 0, df["Exports_ed99"].fillna(0.0) / df["Imports_ed99"], np.nan)

    # PRIMARY: Net-Import Exposure Index; SENSITIVITY: gross (Table S7B)
    df["Exposure_net"] = df["Dep_net"] * df["Nut"] * df["Conc"]
    df["Exposure_net_qtyHHI"] = df["Dep_net"] * df["Nut"] * df["Conc_qty"]
    df["Exposure_net_lweHHI"] = df["Dep_net"] * df["Nut"] * df["Conc_lwe"]
    df["Exposure_gross"] = df["Dep"] * df["Nut"] * df["Conc"]
    df["Rank_net"] = df["Exposure_net"].rank(ascending=False, method="min").astype(int)
    df["Rank_gross"] = df["Exposure_gross"].rank(ascending=False, method="min").astype(int)

    df["NE_Income_Raw"] = df["ISO3"].map(iso_inc)
    df["Income_Group"] = df["NE_Income_Raw"].map(collapse_income_4)
    df["Is_LMIC"] = df["Income_Group"].isin(["Low Income", "Lower-Middle Income", "Upper-Middle Income"])
    df["Is_SIDS"] = df["ISO3"].isin(SIDS_ISO3)
    df["Is_High_Income"] = df["Income_Group"] == "High Income"
    df["Is_HIC_NonSIDS"] = df["Is_High_Income"] & (~df["Is_SIDS"])
    df["Is_HIC_Entrepot"] = df["Is_HIC_NonSIDS"] & (df["Dep_net"] > 0) & (df["Exp_Imp_Ratio_FAO"] >= ENTREPOT_EXP_IMP_RATIO)
    df["Is_HIC_Entrepot_ge050"] = df["Is_HIC_NonSIDS"] & (df["Dep_net"] > 0) & (df["Exp_Imp_Ratio_FAO"] >= 0.50)
    df["Is_HIC_Net_Consumer"] = df["Is_HIC_NonSIDS"] & (df["Dep_net"] > 0) & (~df["Is_HIC_Entrepot"])

    def _cat(r: pd.Series) -> str:
        if r["Is_HIC_NonSIDS"]:
            if r["Dep_net"] <= 0:
                return "High-Income Net Exporter"
            return "High-Income Re-Export Entrepôt (Exp/Imp ≥ 0.30)" if r["Is_HIC_Entrepot"] else "High-Income Net-Importing Consumer (Exp/Imp < 0.30)"
        if r["Is_SIDS"]:
            return "Food-Deficit SIDS" if r["Dep_net"] > 0 else "Net-Exporting Canning/Fishing SIDS"
        if r["Is_LMIC"] and r["Dep_net"] > 0:
            return "Food-Deficit LMIC"
        return "Net-Exporting LMIC"

    df["Food_System_Category"] = df.apply(_cat, axis=1)
    df["HIC_Group_Label"] = np.where(df["Is_HIC_NonSIDS"] & (df["Dep_net"] > 0), "High-Income Net Importers & Entrepôts", "")
    df["Is_Food_Deficit_LMIC_SIDS"] = (df["Is_LMIC"] | df["Is_SIDS"]) & (~df["Is_HIC_NonSIDS"]) & (df["Dep_net"] > 0)
    df["Fish_Share_Total_Protein_Pct"] = 100.0 * df["Fish_Protein_g_cap_day"] / df["Total_Protein_g_cap_day"]
    df["Imported_Fish_Protein_Gross_t_yr"] = df["Fish_Protein_t_yr"] * df["Dep"]
    df["Imported_Fish_Protein_Net_t_yr"] = df["Fish_Protein_t_yr"] * df["Dep_net"]
    df["Low_Intake_Enclave_Flag"] = df["Fish_Protein_g_cap_day"] < 2.0
    df["In_Top30_Net"] = df["Rank_net"] <= 30
    df["In_Top15_Net"] = df["Rank_net"] <= 15
    df["In_Top30_Gross"] = df["Rank_gross"] <= 30
    df["In_Top15_Gross"] = df["Rank_gross"] <= 15
    df["Meets_NetDep50_Nut15"] = (df["Dep_net"] >= 0.50) & (df["Nut"] >= 0.15)
    df = df.sort_values(["Rank_net", "Rank_gross"]).reset_index(drop=True)

    net_pos = df[df["Dep_net"] > 0].copy()
    log_imp = np.log10(df["Imports_USD_Mean_2019_2022"].clip(lower=1.0))
    log_imp_pos = np.log10(net_pos["Imports_USD_Mean_2019_2022"].clip(lower=1.0))
    r_sz_sp, p_sz_sp = stats.spearmanr(df["Exposure_net"], log_imp)
    r_sz_pe, p_sz_pe = stats.pearsonr(df["Exposure_net"], log_imp)
    r_sz_pos_sp, p_sz_pos_sp = stats.spearmanr(net_pos["Exposure_net"], log_imp_pos)
    r_qty_sp, _ = stats.spearmanr(df["Exposure_net"], df["Exposure_net_qtyHHI"])
    r_lwe_sp, _ = stats.spearmanr(df["Exposure_net"], df["Exposure_net_lweHHI"])
    r_gross_all, _ = stats.spearmanr(df["Exposure_net"], df["Exposure_gross"])
    r_gross_pos, _ = stats.spearmanr(net_pos["Exposure_net"], net_pos["Exposure_gross"])
    geom_net = (df["Dep_net"].rank(pct=True) * df["Nut"].rank(pct=True) * df["Conc"].rank(pct=True)) ** (1.0 / 3.0)
    r_geom_net, _ = stats.spearmanr(df["Exposure_net"], geom_net)
    r_geom_pos, _ = stats.spearmanr(net_pos["Exposure_net"], geom_net.loc[net_pos.index])
    r_no_dep, _ = stats.spearmanr(net_pos["Exposure_net"], net_pos["Nut"] * net_pos["Conc"])
    r_no_nut, _ = stats.spearmanr(net_pos["Exposure_net"], net_pos["Dep_net"] * net_pos["Conc"])
    r_no_conc, _ = stats.spearmanr(net_pos["Exposure_net"], net_pos["Dep_net"] * net_pos["Nut"])
    pop_total = float(df["Population_M"].sum())

    def _cohort(sub: pd.DataFrame, desc: str) -> dict:
        pop = float(sub["Population_M"].sum())
        wts = sub["Population_M"].to_numpy()
        ok = pop > 0
        return {
            "description": desc,
            "n_economies": int(len(sub)),
            "population_millions": round(pop, 2),
            "share_of_175_pop_pct": round(100.0 * pop / pop_total, 2),
            "fish_protein_supply_kt_yr": round(float(sub["Fish_Protein_t_yr"].sum() / 1000.0), 2),
            "imported_fish_protein_gross_kt_yr": round(float(sub["Imported_Fish_Protein_Gross_t_yr"].sum() / 1000.0), 2),
            "imported_fish_protein_net_kt_yr": round(float(sub["Imported_Fish_Protein_Net_t_yr"].sum() / 1000.0), 2),
            "pop_weighted_fish_share_animal_protein_pct": round(float(np.average(sub["Nut"], weights=wts) * 100.0), 2) if ok else 0.0,
            "unweighted_mean_fish_share_animal_protein_pct": round(float(sub["Nut"].mean() * 100.0), 2) if len(sub) else 0.0,
            "pop_weighted_gross_dep_pct": round(float(np.average(sub["Dep"], weights=wts) * 100.0), 2) if ok else 0.0,
            "pop_weighted_net_dep_pct": round(float(np.average(sub["Dep_net"], weights=wts) * 100.0), 2) if ok else 0.0,
            "pop_weighted_fish_protein_g_cap_day": round(float(np.average(sub["Fish_Protein_g_cap_day"], weights=wts)), 2) if ok else 0.0,
            "n_low_intake_enclaves_lt2g": int(sub["Low_Intake_Enclave_Flag"].sum()),
            "iso3_list": sub["ISO3"].tolist(),
        }

    t30n, t15n = df[df["In_Top30_Net"]], df[df["In_Top15_Net"]]
    t30n_lmic, t15n_lmic = t30n[t30n["Is_Food_Deficit_LMIC_SIDS"]], t15n[t15n["Is_Food_Deficit_LMIC_SIDS"]]
    t30n_hic = t30n[t30n["Is_HIC_NonSIDS"]]
    t30g = df[df["In_Top30_Gross"]]
    t30g_lmic_all, t30g_lmic_def = t30g[~t30g["Is_HIC_NonSIDS"]], t30g[t30g["Is_Food_Deficit_LMIC_SIDS"]]
    net_exp_gross_top30 = t30g[(t30g["Dep_net"] <= 0)]["ISO3"].tolist()

    summary = {
        "primary_index": "Net-Import Exposure Index (Exposure_net = Dep_net * Nut * Conc; Dep_net = min[1, max(0, Imp-Exp)/DomSup]; 99 edible HS92 codes; 2019-2022 mean)",
        "sensitivity_index": "Gross Exposure Index (Dep * Nut * Conc), Table S7B",
        "window": "2019-2022 mean",
        "n_economies_total": int(len(df)),
        "n_net_importers_dep_net_gt_0": int(len(net_pos)),
        "top30_net_threshold": round(float(t30n["Exposure_net"].min()), 5),
        "top15_net_threshold": round(float(t15n["Exposure_net"].min()), 5),
        "net_exporters_in_gross_top30_removed_by_net_index": net_exp_gross_top30,
        "hic_classification_rule": f"High-Income non-SIDS with Dep_net>0: Re-Export Entrepôt if FAOSTAT Exp/Imp >= {ENTREPOT_EXP_IMP_RATIO}, else Net-Importing Consumer; umbrella label 'High-Income Net Importers & Entrepôts'",
        "hic_in_top30_net": t30n_hic[["ISO3", "Area", "Food_System_Category", "Exp_Imp_Ratio_FAO", "Exp_Imp_Ratio_BACI_Value", "Dep_net"]].round(3).to_dict(orient="records"),
        "category_counts_all175": df["Food_System_Category"].value_counts().to_dict(),
        "cohorts": {
            "all_175_economies": _cohort(df, "All 175 exposure-indexed national food systems"),
            "primary_top30_net_all": _cohort(t30n, "Primary Top 30 Net-Import Exposure (all economies)"),
            "primary_top30_net_lmics_sids": _cohort(t30n_lmic, "Primary Top 30: strictly net-deficit LMICs & SIDS (excl. High-Income Net Importers & Entrepôts)"),
            "primary_top30_net_lmics_sids_excl_low_intake": _cohort(t30n_lmic[~t30n_lmic["Low_Intake_Enclave_Flag"]], "Primary Top 30 net-deficit LMICs & SIDS excl. low-intake enclaves (<2 g fish protein/cap/day)"),
            "primary_top30_net_hic": _cohort(t30n_hic, "High-Income Net Importers & Entrepôts in Primary Top 30"),
            "primary_top15_net_all": _cohort(t15n, "Primary Top 15 Net-Import Exposure (all economies)"),
            "primary_top15_net_lmics_sids": _cohort(t15n_lmic, "Primary Top 15: strictly net-deficit LMICs & SIDS"),
            "threshold_netdep50_nut15_lmics_sids": _cohort(df[df["Meets_NetDep50_Nut15"] & df["Is_Food_Deficit_LMIC_SIDS"]], "Policy threshold: Dep_net >= 50% & fish/animal protein >= 15% among net-deficit LMICs & SIDS"),
            "sensitivity_top30_gross_lmics_sids_all": _cohort(t30g_lmic_all, "Sensitivity (gross Dep): Top 30 excl. High-Income non-SIDS (incl. net exporters)"),
            "sensitivity_top30_gross_lmics_sids_net_deficit": _cohort(t30g_lmic_def, "Sensitivity (gross Dep): Top 30 strictly net-deficit LMICs & SIDS"),
        },
        "construct_validity_net_exposure": {
            "spearman_vs_log_imports_all175": round(float(r_sz_sp), 4), "p_vs_log_imports_all175": round(float(p_sz_sp), 4),
            "pearson_vs_log_imports_all175": round(float(r_sz_pe), 4), "p_pearson_all175": round(float(p_sz_pe), 4),
            "spearman_vs_log_imports_net_importers": round(float(r_sz_pos_sp), 4), "p_vs_log_imports_net_importers": round(float(p_sz_pos_sp), 4),
            "spearman_vs_tonnage_HHI_all175": round(float(r_qty_sp), 4), "spearman_vs_lwe_HHI_all175": round(float(r_lwe_sp), 4),
            "spearman_vs_geomean_pct_all175": round(float(r_geom_net), 4), "spearman_vs_geomean_pct_net_importers": round(float(r_geom_pos), 4),
            "spearman_vs_gross_exposure_all175": round(float(r_gross_all), 4), "spearman_vs_gross_exposure_net_importers": round(float(r_gross_pos), 4),
            "spearman_no_Dep_net_importers": round(float(r_no_dep), 4), "spearman_no_Nut_net_importers": round(float(r_no_nut), 4),
            "spearman_no_Conc_net_importers": round(float(r_no_conc), 4),
        },
        "primary_top30_countries": [
            {
                "Rank_net": int(r["Rank_net"]), "Rank_gross": int(r["Rank_gross"]), "ISO3": str(r["ISO3"]), "Area": str(r["Area"]),
                "Food_System_Category": str(r["Food_System_Category"]), "Geopolitical_Bloc": str(r["Geopolitical_Bloc"]),
                "Population_M": round(float(r["Population_M"]), 3), "Dep_net": round(float(r["Dep_net"]), 4), "Dep_gross": round(float(r["Dep"]), 4),
                "Nut": round(float(r["Nut"]), 4), "Conc": round(float(r["Conc"]), 4),
                "Exposure_net": round(float(r["Exposure_net"]), 5), "Exposure_gross": round(float(r["Exposure_gross"]), 5),
                "Fish_Protein_g_cap_day": round(float(r["Fish_Protein_g_cap_day"]), 2),
                "Fish_Share_Total_Protein_Pct": round(float(r["Fish_Share_Total_Protein_Pct"]), 2),
                "Low_Intake_Enclave": bool(r["Low_Intake_Enclave_Flag"]),
            }
            for _, r in t30n.iterrows()
        ],
    }
    return df, summary


# -----------------------------------------------------------------------------
# 4. HUB / NEIGHBOUR-CORRIDOR DECOMPOSITION + ALIGNED EQ. 4 (Spec)
# -----------------------------------------------------------------------------
def compute_hub_and_corridor_dependence(ap_ed, pop_df, iso_inc, iso_name, reg_df, neighbors) -> tuple[pd.DataFrame, dict]:
    bloc_map = dict(zip(reg_df["ISO3"], reg_df["Bloc_Canon"]))
    p = ap_ed[ap_ed["Year"].isin(EXPO_YEARS)].copy()
    pq = p[p["Has_Qty"]].copy()
    p_va, pq_va = p[p["Processing_Form"].isin(VA_FORMS)], pq[pq["Processing_Form"].isin(VA_FORMS)]

    def corridor(imp: str, exp: str) -> str:
        if exp in neighbors.get(imp, set()):
            return "Neighbour-Border Corridor"
        same = bloc_map.get(exp, "Other") == bloc_map.get(imp, "Other2")
        if exp in PROCESSING_HUBS_5 and not same:
            return "Distant Processing Hub (CHN/THA/VNM/POL/NLD)"
        if same:
            return "Regional Same-Bloc (Non-Contiguous)"
        return "Distant Intercontinental Supplier"

    pairs = p[["Importer_ISO3", "Exporter_ISO3"]].drop_duplicates()
    cmap = {(i, e): corridor(i, e) for i, e in pairs.itertuples(index=False)}
    p["Corridor"] = [cmap[(i, e)] for i, e in zip(p["Importer_ISO3"], p["Exporter_ISO3"])]
    pq["Corridor"] = [cmap[(i, e)] for i, e in zip(pq["Importer_ISO3"], pq["Exporter_ISO3"])]
    CTYPES = ["Neighbour-Border Corridor", "Regional Same-Bloc (Non-Contiguous)", "Distant Processing Hub (CHN/THA/VNM/POL/NLD)", "Distant Intercontinental Supplier"]

    all_baci_lmic_sids = {c for c in p["Importer_ISO3"].unique()
                          if (collapse_income_4(iso_inc.get(c)) in ("Low Income", "Lower-Middle Income", "Upper-Middle Income") or c in SIDS_ISO3)
                          and not (collapse_income_4(iso_inc.get(c)) == "High Income" and c not in SIDS_ISO3)}
    t30_net = set(pop_df.loc[pop_df["In_Top30_Net"] & pop_df["Is_Food_Deficit_LMIC_SIDS"], "ISO3"])
    t15_net = set(pop_df.loc[pop_df["In_Top15_Net"] & pop_df["Is_Food_Deficit_LMIC_SIDS"], "ISO3"])
    t30_gross = set(pop_df.loc[pop_df["In_Top30_Gross"] & (~pop_df["Is_HIC_NonSIDS"]), "ISO3"])

    def _sh(ser, keys, den):
        return round(100.0 * float(ser.reindex(keys, fill_value=0.0).sum()) / den, 2) if den > 0 else 0.0

    def _agg(imp_set):
        f = (lambda d: d) if imp_set is None else (lambda d: d[d["Importer_ISO3"].isin(imp_set)])
        sv, sq, sv_va, sq_va = f(p), f(pq), f(p_va), f(pq_va)
        tv, tq = float(sv["Value_Real_USD"].sum()), float(sq["Quantity_t"].sum())
        tv_va, tq_va = float(sv_va["Value_Real_USD"].sum()), float(sq_va["Quantity_t"].sum())
        hv, hq = sv.groupby("Exporter_ISO3")["Value_Real_USD"].sum(), sq.groupby("Exporter_ISO3")["Quantity_t"].sum()
        hv_va, hq_va = sv_va.groupby("Exporter_ISO3")["Value_Real_USD"].sum(), sq_va.groupby("Exporter_ISO3")["Quantity_t"].sum()
        cv, cq = sv.groupby("Corridor")["Value_Real_USD"].sum(), sq.groupby("Corridor")["Quantity_t"].sum()
        return {
            "n_importers": int(sv["Importer_ISO3"].nunique()),
            "total_real_usd_bn": round(tv / 1e9, 3),
            "total_net_weight_Mt": round(tq / 1e6, 3),
            "va_share_of_total_imports_val_pct": round(100.0 * tv_va / tv, 2) if tv > 0 else 0.0,
            "va_share_of_total_imports_qty_pct": round(100.0 * tq_va / tq, 2) if tq > 0 else 0.0,
            "all_seafood": {
                "hubs4_val_pct": _sh(hv, PROCESSING_HUBS_4, tv), "hubs4_qty_pct": _sh(hq, PROCESSING_HUBS_4, tq),
                "hubs5_val_pct": _sh(hv, PROCESSING_HUBS_5, tv), "hubs5_qty_pct": _sh(hq, PROCESSING_HUBS_5, tq),
                "asian2_CHN_THA_val_pct": _sh(hv, ASIAN_HUBS_2, tv), "asian2_CHN_THA_qty_pct": _sh(hq, ASIAN_HUBS_2, tq),
                "euro2_POL_NLD_val_pct": _sh(hv, EURO_HUBS_2, tv), "euro2_POL_NLD_qty_pct": _sh(hq, EURO_HUBS_2, tq),
                "CHN_val_pct": _sh(hv, ["CHN"], tv), "THA_val_pct": _sh(hv, ["THA"], tv),
                "POL_val_pct": _sh(hv, ["POL"], tv), "NLD_val_pct": _sh(hv, ["NLD"], tv), "VNM_val_pct": _sh(hv, ["VNM"], tv),
                "euro2_POL_NLD_real_usd_M": round(float(hv.reindex(EURO_HUBS_2, fill_value=0.0).sum()) / 1e6, 2),
            },
            "value_added_processed": {
                "va_real_usd_bn": round(tv_va / 1e9, 3), "va_net_weight_Mt": round(tq_va / 1e6, 3),
                "hubs4_val_pct": _sh(hv_va, PROCESSING_HUBS_4, tv_va), "hubs4_qty_pct": _sh(hq_va, PROCESSING_HUBS_4, tq_va),
                "hubs5_val_pct": _sh(hv_va, PROCESSING_HUBS_5, tv_va), "hubs5_qty_pct": _sh(hq_va, PROCESSING_HUBS_5, tq_va),
                "asian2_CHN_THA_val_pct": _sh(hv_va, ASIAN_HUBS_2, tv_va), "asian2_CHN_THA_qty_pct": _sh(hq_va, ASIAN_HUBS_2, tq_va),
                "euro2_POL_NLD_val_pct": _sh(hv_va, EURO_HUBS_2, tv_va), "euro2_POL_NLD_qty_pct": _sh(hq_va, EURO_HUBS_2, tq_va),
                "CHN_val_pct": _sh(hv_va, ["CHN"], tv_va), "CHN_qty_pct": _sh(hq_va, ["CHN"], tq_va),
                "THA_val_pct": _sh(hv_va, ["THA"], tv_va), "THA_qty_pct": _sh(hq_va, ["THA"], tq_va),
                "POL_val_pct": _sh(hv_va, ["POL"], tv_va), "NLD_val_pct": _sh(hv_va, ["NLD"], tv_va),
                "euro2_POL_NLD_real_usd_M": round(float(hv_va.reindex(EURO_HUBS_2, fill_value=0.0).sum()) / 1e6, 2),
            },
            "corridor_type_shares": {
                c: {"val_pct": round(100.0 * float(cv.get(c, 0.0)) / tv, 2) if tv > 0 else 0.0,
                    "qty_pct": round(100.0 * float(cq.get(c, 0.0)) / tq, 2) if tq > 0 else 0.0}
                for c in CTYPES
            },
        }

    cohorts = {
        "global_all": None,
        "all_lmics_sids_baci": all_baci_lmic_sids,
        "primary_top30_net_lmics_sids": t30_net,
        "primary_top15_net_lmics_sids": t15_net,
        "sensitivity_top30_gross_lmics_sids": t30_gross,
    }
    agg = {k: _agg(s) for k, s in cohorts.items()}

    # Libya / Thailand transparency (incl. canned tuna HS 160414)
    def _lby(imp_set):
        va = p_va[p_va["Importer_ISO3"].isin(imp_set)]
        tha_va = float(va[va["Exporter_ISO3"] == "THA"]["Value_Real_USD"].sum())
        lby_tha = va[(va["Importer_ISO3"] == "LBY") & (va["Exporter_ISO3"] == "THA")]
        lby_tha_tuna = float(lby_tha[lby_tha["HS92_Code"] == "160414"]["Value_Real_USD"].sum())
        tot = float(va["Value_Real_USD"].sum())
        ex = va[va["Importer_ISO3"] != "LBY"]
        return {
            "LBY_in_cohort": "LBY" in imp_set,
            "THA_VA_real_usd_M_4yr": round(tha_va / 1e6, 2),
            "LBY_from_THA_VA_real_usd_M_4yr": round(float(lby_tha["Value_Real_USD"].sum()) / 1e6, 2),
            "LBY_from_THA_canned_tuna_160414_real_usd_M_4yr": round(lby_tha_tuna / 1e6, 2),
            "LBY_share_of_THA_VA_pct": round(100.0 * float(lby_tha["Value_Real_USD"].sum()) / tha_va, 2) if tha_va > 0 else 0.0,
            "LBY_canned_tuna_share_of_THA_VA_pct": round(100.0 * lby_tha_tuna / tha_va, 2) if tha_va > 0 else 0.0,
            "THA_VA_share_pct": round(100.0 * tha_va / tot, 2) if tot > 0 else 0.0,
            "THA_VA_share_excl_LBY_pct": round(100.0 * float(ex[ex["Exporter_ISO3"] == "THA"]["Value_Real_USD"].sum()) / float(ex["Value_Real_USD"].sum()), 2) if len(ex) else 0.0,
            "CHN_THA_VA_share_excl_LBY_pct": round(100.0 * float(ex[ex["Exporter_ISO3"].isin(ASIAN_HUBS_2)]["Value_Real_USD"].sum()) / float(ex["Value_Real_USD"].sum()), 2) if len(ex) else 0.0,
        }

    libya_diag = {"primary_top30_net_lmics_sids": _lby(t30_net), "primary_top15_net_lmics_sids": _lby(t15_net)}

    dy_v = p.groupby(["Importer_ISO3", "Exporter_ISO3"])["Value_Real_USD"].sum().reset_index()
    dy_q = pq.groupby(["Importer_ISO3", "Exporter_ISO3"])["Quantity_t"].sum().reset_index()
    dy_l = pq.groupby(["Importer_ISO3", "Exporter_ISO3"])["Q_LWE"].sum().reset_index()
    dy_va_v = p_va.groupby(["Importer_ISO3", "Exporter_ISO3"])["Value_Real_USD"].sum().reset_index()
    dy_va_q = pq_va.groupby("Importer_ISO3")["Quantity_t"].sum()
    corr_v = p.groupby(["Importer_ISO3", "Corridor"])["Value_Real_USD"].sum().unstack(fill_value=0.0)

    rows = []
    for _, r in pop_df.iterrows():
        iso = str(r["ISO3"])
        sv = dy_v[dy_v["Importer_ISO3"] == iso].sort_values("Value_Real_USD", ascending=False)
        sq = dy_q[dy_q["Importer_ISO3"] == iso].sort_values("Quantity_t", ascending=False)
        sl = dy_l[dy_l["Importer_ISO3"] == iso].sort_values("Q_LWE", ascending=False)
        sv_va = dy_va_v[dy_va_v["Importer_ISO3"] == iso]
        tv, tq, tl, tv_va = float(sv["Value_Real_USD"].sum()), float(sq["Quantity_t"].sum()), float(sl["Q_LWE"].sum()), float(sv_va["Value_Real_USD"].sum())
        t1_v = str(sv.iloc[0]["Exporter_ISO3"]) if len(sv) else ""
        t1_v_pct = 100.0 * float(sv.iloc[0]["Value_Real_USD"]) / tv if tv > 0 else 0.0
        t2_v_pct = 100.0 * float(sv.iloc[:2]["Value_Real_USD"].sum()) / tv if tv > 0 else 0.0
        t1_q = str(sq.iloc[0]["Exporter_ISO3"]) if len(sq) else ""
        t1_q_pct = 100.0 * float(sq.iloc[0]["Quantity_t"]) / tq if tq > 0 else 0.0
        t1_l_pct = 100.0 * float(sl.iloc[0]["Q_LWE"]) / tl if tl > 0 else 0.0
        svm = dict(zip(sv["Exporter_ISO3"], sv["Value_Real_USD"]))
        svam = dict(zip(sv_va["Exporter_ISO3"], sv_va["Value_Real_USD"]))
        cv = corr_v.loc[iso] if iso in corr_v.index else pd.Series(dtype=float)

        def pv(keys, mp=svm, den=tv):
            return 100.0 * sum(mp.get(k, 0.0) for k in keys) / den if den > 0 else 0.0

        rows.append({
            "Rank_net": int(r["Rank_net"]), "Rank_gross": int(r["Rank_gross"]), "ISO3": iso, "Area": str(r["Area"]),
            "Food_System_Category": str(r["Food_System_Category"]),
            "Is_Food_Deficit_LMIC_SIDS": bool(r["Is_Food_Deficit_LMIC_SIDS"]),
            "In_Top30_Net": bool(r["In_Top30_Net"]), "In_Top15_Net": bool(r["In_Top15_Net"]), "In_Top30_Gross": bool(r["In_Top30_Gross"]),
            "Population_M": float(r["Population_M"]), "Dep_net": float(r["Dep_net"]), "Dep_gross": float(r["Dep"]),
            "Imp_Real_USD_M_4yr": tv / 1e6,
            "Imp_VA_Share_Val_Pct": 100.0 * tv_va / tv if tv > 0 else 0.0,
            "Imp_VA_Share_Qty_Pct": 100.0 * float(dy_va_q.get(iso, 0.0)) / tq if tq > 0 else 0.0,
            "Top1_Val_ISO3": t1_v, "Top1_Val_Name": iso_name.get(t1_v, t1_v),
            "Top1_Corridor_Type": cmap.get((iso, t1_v), "") if t1_v else "",
            "Top1_Is_Land_Neighbour": t1_v in neighbors.get(iso, set()),
            "Top1_Val_Share_Pct": t1_v_pct, "Top2_Val_Share_Pct": t2_v_pct,
            "Top1_Qty_ISO3": t1_q, "Top1_Qty_Share_Pct": t1_q_pct, "Top1_LWE_Share_Pct": t1_l_pct,
            "CHN_Val_Share_Pct": pv(["CHN"]), "THA_Val_Share_Pct": pv(["THA"]),
            "POL_Val_Share_Pct": pv(["POL"]), "NLD_Val_Share_Pct": pv(["NLD"]),
            "Asian2_Hubs_Val_Share_Pct": pv(ASIAN_HUBS_2), "Euro2_Hubs_Val_Share_Pct": pv(EURO_HUBS_2),
            "VA_Asian2_Val_Share_Pct": pv(ASIAN_HUBS_2, svam, tv_va), "VA_Euro2_Val_Share_Pct": pv(EURO_HUBS_2, svam, tv_va),
            "Neighbour_Border_Val_Share_Pct": 100.0 * float(cv.get(CTYPES[0], 0.0)) / tv if tv > 0 else 0.0,
            "Regional_SameBloc_Val_Share_Pct": 100.0 * float(cv.get(CTYPES[1], 0.0)) / tv if tv > 0 else 0.0,
            "Distant_Hub_Val_Share_Pct": 100.0 * float(cv.get(CTYPES[2], 0.0)) / tv if tv > 0 else 0.0,
            "Distant_Other_Val_Share_Pct": 100.0 * float(cv.get(CTYPES[3], 0.0)) / tv if tv > 0 else 0.0,
            # Eq. (4) aligned on 2019-2022 (FAOSTAT FBS 2019-2022 and BACI 2019-2022)
            "CF_Top1_DomSupply_Net_NetWt_Pct": float(r["Dep_net"]) * t1_q_pct,
            "CF_Top1_DomSupply_Net_LWE_Pct": float(r["Dep_net"]) * t1_l_pct,
            "CF_Top1_DomSupply_Gross_LWE_Pct": float(r["Dep"]) * t1_l_pct,
        })
    hub_df = pd.DataFrame(rows).sort_values("Rank_net").reset_index(drop=True)

    def _cf(sub: pd.DataFrame) -> dict:
        wp = sub["Population_M"].to_numpy()
        return {
            "n_economies": int(len(sub)),
            "population_millions": round(float(sub["Population_M"].sum()), 2),
            "unweighted_mean_top1_val_pct": round(float(sub["Top1_Val_Share_Pct"].mean()), 2),
            "median_top1_val_pct": round(float(sub["Top1_Val_Share_Pct"].median()), 2),
            "unweighted_mean_top2_val_pct": round(float(sub["Top2_Val_Share_Pct"].mean()), 2),
            "pop_weighted_top1_val_pct": round(float(np.average(sub["Top1_Val_Share_Pct"], weights=wp)), 2),
            "n_top1_val_ge_50pct": int((sub["Top1_Val_Share_Pct"] >= 50.0).sum()),
            "n_top1_qty_ge_50pct": int((sub["Top1_Qty_Share_Pct"] >= 50.0).sum()),
            "n_chn_is_top1": int((sub["Top1_Val_ISO3"] == "CHN").sum()),
            "chn_top1_iso3_list": sub.loc[sub["Top1_Val_ISO3"] == "CHN", "ISO3"].tolist(),
            "top1_corridor_type_counts": sub["Top1_Corridor_Type"].value_counts().to_dict(),
            "n_top1_land_neighbour": int(sub["Top1_Is_Land_Neighbour"].sum()),
            "unweighted_mean_neighbour_border_val_pct": round(float(sub["Neighbour_Border_Val_Share_Pct"].mean()), 2),
            "unweighted_mean_distant_hub_val_pct": round(float(sub["Distant_Hub_Val_Share_Pct"].mean()), 2),
            "unweighted_mean_imp_va_share_val_pct": round(float(sub["Imp_VA_Share_Val_Pct"].mean()), 2),
            "unweighted_mean_imp_va_share_qty_pct": round(float(sub["Imp_VA_Share_Qty_Pct"].mean()), 2),
            "unweighted_mean_cf_top1_net_NetWt_pct": round(float(sub["CF_Top1_DomSupply_Net_NetWt_Pct"].mean()), 2),
            "unweighted_mean_cf_top1_net_LWE_pct": round(float(sub["CF_Top1_DomSupply_Net_LWE_Pct"].mean()), 2),
            "unweighted_mean_cf_top1_gross_LWE_pct": round(float(sub["CF_Top1_DomSupply_Gross_LWE_Pct"].mean()), 2),
            "pop_weighted_cf_top1_net_LWE_pct": round(float(np.average(sub["CF_Top1_DomSupply_Net_LWE_Pct"], weights=wp)), 2),
        }

    s30 = hub_df[hub_df["In_Top30_Net"] & hub_df["Is_Food_Deficit_LMIC_SIDS"]]
    s15 = hub_df[hub_df["In_Top15_Net"] & hub_df["Is_Food_Deficit_LMIC_SIDS"]]
    summary = {
        "window_aligned": "2019-2022 BACI HS92 (99 edible codes), aligned to FAOSTAT FBS 2019-2022 for Eq. (4): CF_Top1_j = Dep_net_j * s_Top1_qty_j",
        "corridor_rule": "Neighbour-Border = shares land border (Natural Earth 1:50m, 2 km tolerance) > Distant Processing Hub (CHN/THA/VNM/POL/NLD outside importer bloc) > Regional Same-Bloc > Distant Intercontinental",
        "aggregate_hub_shares_2019_2022": agg,
        "libya_thailand_concentration_diagnostic": libya_diag,
        "counterfactual_corridor_disruption": {"primary_top30_net_lmics_sids": _cf(s30), "primary_top15_net_lmics_sids": _cf(s15)},
        "primary_top30_net_lmic_profiles": s30[[
            "Rank_net", "ISO3", "Area", "Population_M", "Top1_Val_ISO3", "Top1_Val_Name", "Top1_Corridor_Type",
            "Top1_Val_Share_Pct", "Top2_Val_Share_Pct", "Imp_VA_Share_Val_Pct", "Imp_VA_Share_Qty_Pct",
            "Asian2_Hubs_Val_Share_Pct", "Euro2_Hubs_Val_Share_Pct", "Neighbour_Border_Val_Share_Pct", "Distant_Hub_Val_Share_Pct",
            "CF_Top1_DomSupply_Net_NetWt_Pct", "CF_Top1_DomSupply_Net_LWE_Pct"]].round(2).to_dict(orient="records"),
    }
    return hub_df, summary


# -----------------------------------------------------------------------------
# 5. TROPHIC ASYMMETRY (CLEAN BLOCS + FEED-ADJ SALMON + LWE) & HHI (Spec, Spec)
# -----------------------------------------------------------------------------
def compute_trophic_and_hhi_upgraded(ap_ed: pd.DataFrame, reg_df: pd.DataFrame, iso_inc: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    apq = ap_ed[ap_ed["Has_Qty"]].copy()
    apq["TL_wild"] = apq["Species_Group"].map(SP_TL_WILD)
    apq["TL_s28"] = np.where(apq["Species_Group"] == SALMON, 2.8, apq["TL_wild"])
    apq["TL_s30"] = np.where(apq["Species_Group"] == SALMON, 3.0, apq["TL_wild"])
    bloc_map = dict(zip(reg_df["ISO3"], reg_df["Bloc_Canon"]))
    apq["Exp_Bloc"] = apq["Exporter_ISO3"].map(bloc_map).fillna("Other / Oceanic Territories")
    apq["Imp_Bloc"] = apq["Importer_ISO3"].map(bloc_map).fillna("Other / Oceanic Territories")
    legacy_ssa = set(reg_df.loc[reg_df["Bloc_Canon"] == "Sub-Saharan Africa", "ISO3"]) | set(MOVED_OUT_OF_SSA)
    apq["Exp_Bloc_LegacySSA"] = np.where(apq["Exporter_ISO3"].isin(legacy_ssa), "Sub-Saharan Africa (legacy incl. moved SIDS/territories)", apq["Exp_Bloc"])
    apq["Imp_Bloc_LegacySSA"] = np.where(apq["Importer_ISO3"].isin(legacy_ssa), "Sub-Saharan Africa (legacy incl. moved SIDS/territories)", apq["Imp_Bloc"])
    inc4 = {c: collapse_income_4(iso_inc.get(c)) for c in set(apq["Exporter_ISO3"]) | set(apq["Importer_ISO3"])}
    apq["Exp_Inc4"] = apq["Exporter_ISO3"].map(inc4)
    apq["Imp_Inc4"] = apq["Importer_ISO3"].map(inc4)
    apq["Exp_Inc2"] = np.where(apq["Exp_Inc4"] == "High Income", "High Income", "LMICs (Combined)")
    apq["Imp_Inc2"] = np.where(apq["Imp_Inc4"] == "High Income", "High Income", "LMICs (Combined)")

    regimes = {  # name: (TL column, weight column)
        "nw": ("TL_wild", "Quantity_t"), "n28": ("TL_s28", "Quantity_t"), "n30": ("TL_s30", "Quantity_t"),
        "lw": ("TL_wild", "Q_LWE"), "l28": ("TL_s28", "Q_LWE"), "l30": ("TL_s30", "Q_LWE"),
        "lxb": ("TL_wild", "Q_LWE_excl"),
    }
    for k, (tl, wcol) in regimes.items():
        apq[f"TLQ_{k}"] = apq[tl] * apq[wcol]
    apq["Q_Pel"] = np.where(apq["Species_Group"].isin(PELAGIC), apq["Quantity_t"], 0.0)
    apq["Q_Tuna"] = np.where(apq["Species_Group"].isin(TUNA), apq["Quantity_t"], 0.0)
    apq["L_Pel"] = np.where(apq["Species_Group"].isin(PELAGIC), apq["Q_LWE"], 0.0)
    apq["L_Tuna"] = np.where(apq["Species_Group"].isin(TUNA), apq["Q_LWE"], 0.0)
    sum_cols = ["Value_Real_USD", "Quantity_t", "Q_LWE", "Q_LWE_excl", "Q_Pel", "Q_Tuna", "L_Pel", "L_Tuna"] + [f"TLQ_{k}" for k in regimes]

    windows = {
        "1995-2024": apq,
        "1996-2023": apq[apq["Year"].between(1996, 2023)],
        "2019-2023": apq[apq["Year"].isin(HUB_YEARS_5)],
        "1995-2024_excl_HS0304": apq[~apq["HS92_Code"].str.startswith("0304")],
    }
    groupings = [
        ("Regional_Bloc", "Exp_Bloc", "Imp_Bloc"),
        ("Regional_Bloc_LegacySSA_Reconstruction", "Exp_Bloc_LegacySSA", "Imp_Bloc_LegacySSA"),
        ("Income_Group_4", "Exp_Inc4", "Imp_Inc4"),
        ("Income_Group_2", "Exp_Inc2", "Imp_Inc2"),
    ]
    trows, consistency = [], []
    for wname, sub in windows.items():
        for gtype, cx, cm in groupings:
            gx = sub.groupby(cx)[sum_cols].sum().add_prefix("X_")
            gm = sub.groupby(cm)[sum_cols].sum().add_prefix("M_")
            a = gx.join(gm, how="outer").fillna(0.0)
            a.index.name = "Group_Name"
            a = a.reset_index()
            for k, (_, wcol) in regimes.items():
                a[f"MTLx_{k}"] = a[f"X_TLQ_{k}"] / a[f"X_{wcol}"]
                a[f"MTLm_{k}"] = a[f"M_TLQ_{k}"] / a[f"M_{wcol}"]
                consistency.append(abs(float(a[f"X_TLQ_{k}"].sum()) - float(a[f"M_TLQ_{k}"].sum())) / max(float(a[f"X_TLQ_{k}"].sum()), 1.0))
            out = pd.DataFrame({
                "Grouping_Type": gtype, "Window": wname, "Group_Name": a["Group_Name"],
                "MTL_Export": a["MTLx_nw"], "MTL_Import": a["MTLm_nw"],
                "Delta_MTL_Export_Minus_Import": a["MTLx_nw"] - a["MTLm_nw"],
                "Delta_MTL_Import_Minus_Export": a["MTLm_nw"] - a["MTLx_nw"],
                "Delta_MTL_FeedAdj_Salmon28": a["MTLx_n28"] - a["MTLm_n28"],
                "Delta_MTL_FeedAdj_Salmon30": a["MTLx_n30"] - a["MTLm_n30"],
                "Delta_MTL_LWE_Wild": a["MTLx_lw"] - a["MTLm_lw"],
                "Delta_MTL_LWE_FeedAdj": a["MTLx_l28"] - a["MTLm_l28"],
                "Delta_MTL_LWE_FeedAdj_Salmon30": a["MTLx_l30"] - a["MTLm_l30"],
                "Delta_MTL_LWE_ExclBivalves_Wild": a["MTLx_lxb"] - a["MTLm_lxb"],
                "Exp_Qty_Mt": a["X_Quantity_t"] / 1e6, "Imp_Qty_Mt": a["M_Quantity_t"] / 1e6,
                "Exp_LWE_Mt": a["X_Q_LWE"] / 1e6, "Imp_LWE_Mt": a["M_Q_LWE"] / 1e6,
                "Exp_Real_USD_bn": a["X_Value_Real_USD"] / 1e9, "Imp_Real_USD_bn": a["M_Value_Real_USD"] / 1e9,
                "Net_Real_Balance_USD_bn": (a["X_Value_Real_USD"] - a["M_Value_Real_USD"]) / 1e9,
                "Exp_SmallPelagic_Qty_Share_Pct": 100.0 * a["X_Q_Pel"] / a["X_Quantity_t"],
                "Imp_SmallPelagic_Qty_Share_Pct": 100.0 * a["M_Q_Pel"] / a["M_Quantity_t"],
                "Exp_Tuna_Qty_Share_Pct": 100.0 * a["X_Q_Tuna"] / a["X_Quantity_t"],
                "Imp_Tuna_Qty_Share_Pct": 100.0 * a["M_Q_Tuna"] / a["M_Quantity_t"],
                "Exp_Tuna_LWE_Share_Pct": 100.0 * a["X_L_Tuna"] / a["X_Q_LWE"],
                "Imp_SmallPelagic_LWE_Share_Pct": 100.0 * a["M_L_Pel"] / a["M_Q_LWE"],
                "Global_SmallPelagic_Imp_Qty_Share_Pct": 100.0 * a["M_Q_Pel"] / float(a["M_Q_Pel"].sum()),
            }).sort_values("Delta_MTL_Export_Minus_Import")
            trows.append(out)
    trophic_df = pd.concat(trows, ignore_index=True)

    # Sovereign export HHI on 99 edible HS92 codes (excl. HS 0304)
    ap_nf = ap_ed[~ap_ed["HS92_Code"].str.startswith("0304")].copy()
    ap_nf["Species_Clean"] = ap_nf["Species_Group"].map(rename_species_hs92)
    be = ap_nf.groupby(["Year", "Species_Clean", "Exporter_ISO3"])["Value_Real_USD"].sum()
    tot = be.groupby(level=[0, 1]).transform("sum")
    hhi = (10000.0 * ((be / tot) ** 2)).groupby(level=[0, 1]).sum()
    hhi_df = pd.DataFrame({"Export_HHI": hhi.round(2), "Real_USD_bn": (be.groupby(level=[0, 1]).sum() / 1e9).round(3)}).reset_index().rename(columns={"Species_Clean": "Species_Group"})
    piv = hhi_df.pivot(index="Year", columns="Species_Group", values="Export_HHI")
    hhi_dyn = {sp: {"hhi_1996": round(float(piv.loc[1996, sp]), 1), "hhi_2023": round(float(piv.loc[2023, sp]), 1),
                    "hhi_2024": round(float(piv.loc[2024, sp]), 1),
                    "change_1996_2023_pct": round(100.0 * (float(piv.loc[2023, sp]) / float(piv.loc[1996, sp]) - 1.0), 1)}
               for sp in sorted(piv.columns)}

    ap_t = ap_ed.copy()
    ap_t["Typology"] = ap_t["Species_Group"].map(SP_TYPOLOGY)
    ap_t["Imp_HIC"] = ap_t["Importer_ISO3"].map(lambda c: collapse_income_4(iso_inc.get(c)) == "High Income")

    def _snap(sub: pd.DataFrame) -> dict:
        tv = float(sub["Value_Real_USD"].sum())
        sq = sub[sub["Has_Qty"]]
        tq = float(sq["Quantity_t"].sum())
        snf = sub[~sub["HS92_Code"].str.startswith("0304")]
        tv_nf, tq_nf = float(snf["Value_Real_USD"].sum()), float(snf[snf["Has_Qty"]]["Quantity_t"].sum())

        def _g(sp_set):
            sv, sqg = sub[sub["Species_Group"].isin(sp_set)], sq[sq["Species_Group"].isin(sp_set)]
            vs, qs = float(sv["Value_Real_USD"].sum()), float(sqg["Quantity_t"].sum())
            return {"val_share_pct": round(100.0 * vs / tv, 2), "qty_share_pct": round(100.0 * qs / tq, 2),
                    "hic_import_val_share_pct": round(100.0 * float(sv[sv["Imp_HIC"]]["Value_Real_USD"].sum()) / vs, 2) if vs > 0 else 0.0,
                    "lmic_import_qty_share_pct": round(100.0 * float(sqg[~sqg["Imp_HIC"]]["Quantity_t"].sum()) / qs, 2) if qs > 0 else 0.0}

        aq = snf[snf["Typology"] == "Predominantly Aquaculture"]
        return {"farmed_salmon_shrimp": _g({SALMON, "Shrimp & Prawns"}), "small_pelagics_mackerel": _g(PELAGIC),
                "predom_aquaculture_excl_HS0304_val_pct": round(100.0 * float(aq["Value_Real_USD"].sum()) / tv_nf, 2),
                "predom_aquaculture_excl_HS0304_qty_pct": round(100.0 * float(aq[aq["Has_Qty"]]["Quantity_t"].sum()) / tq_nf, 2)}

    def _rec(gt, w):
        return trophic_df[(trophic_df["Grouping_Type"] == gt) & (trophic_df["Window"] == w)].round(4).to_dict(orient="records")

    def _ssa(gt, w, name="Sub-Saharan Africa"):
        r = trophic_df[(trophic_df["Grouping_Type"] == gt) & (trophic_df["Window"] == w) & (trophic_df["Group_Name"] == name)]
        if r.empty:
            return {}
        r = r.iloc[0]
        return {k: round(float(r[k]), 4) for k in ("Delta_MTL_Export_Minus_Import", "Delta_MTL_FeedAdj_Salmon28", "Delta_MTL_LWE_Wild",
                                                    "Exp_Tuna_Qty_Share_Pct", "Imp_SmallPelagic_Qty_Share_Pct", "Exp_Qty_Mt", "Imp_Qty_Mt", "Exp_Real_USD_bn")}

    def _inc(w):
        d = trophic_df[(trophic_df["Grouping_Type"] == "Income_Group_2") & (trophic_df["Window"] == w)].set_index("Group_Name")
        cols = ["Delta_MTL_Export_Minus_Import", "Delta_MTL_FeedAdj_Salmon28", "Delta_MTL_FeedAdj_Salmon30",
                "Delta_MTL_LWE_Wild", "Delta_MTL_LWE_FeedAdj", "Delta_MTL_LWE_FeedAdj_Salmon30", "Delta_MTL_LWE_ExclBivalves_Wild",
                "Global_SmallPelagic_Imp_Qty_Share_Pct"]
        return {g: {c: round(float(d.loc[g, c]), 4) for c in cols} for g in d.index}

    summary = {
        "tl_regimes": {"wild": "static FishBase TLs (salmon 3.9)", "feed_adj_28": "farmed salmon TL=2.8 (Cottrell et al. 2021)",
                       "feed_adj_30": "farmed salmon TL=3.0", "weights": "net product weight (baseline) | indicative LWE (bivalves x0.20) | LWE excl. bivalves"},
        "regional_bloc_1995_2024": _rec("Regional_Bloc", "1995-2024"),
        "regional_bloc_2019_2023": _rec("Regional_Bloc", "2019-2023"),
        "income_group_2tier_1995_2024": _rec("Income_Group_2", "1995-2024"),
        "income_group_2tier_2019_2023": _rec("Income_Group_2", "2019-2023"),
        "income_group_4tier_2019_2023": _rec("Income_Group_4", "2019-2023"),
        "income_2tier_delta_mtl_sensitivity": {"1995-2024": _inc("1995-2024"), "1996-2023": _inc("1996-2023"), "2019-2023": _inc("2019-2023")},
        "ssa_clean_vs_legacy": {
            "clean_1995_2024": _ssa("Regional_Bloc", "1995-2024"), "clean_2019_2023": _ssa("Regional_Bloc", "2019-2023"),
            "legacy_reconstruction_1995_2024": _ssa("Regional_Bloc_LegacySSA_Reconstruction", "1995-2024", "Sub-Saharan Africa (legacy incl. moved SIDS/territories)"),
            "legacy_reconstruction_2019_2023": _ssa("Regional_Bloc_LegacySSA_Reconstruction", "2019-2023", "Sub-Saharan Africa (legacy incl. moved SIDS/territories)"),
        },
        "species_shares_edible99": {"1996": _snap(ap_t[ap_t["Year"] == 1996]), "2019_2023": _snap(ap_t[ap_t["Year"].isin(HUB_YEARS_5)]), "2023": _snap(ap_t[ap_t["Year"] == 2023])},
        "export_hhi_hs92_edible99": hhi_dyn,
        "tlq_export_import_balance_max_rel_error": float(max(consistency)),
    }
    return trophic_df, hhi_df, summary


# -----------------------------------------------------------------------------
# 6. TWO-WAY INTERMEDIATION / PROCESSING HUB INDEX + PAGERANK (Fig 3C)
# -----------------------------------------------------------------------------
def compute_network_intermediation(ap_ed: pd.DataFrame, iso_name: dict[str, str]) -> pd.DataFrame:
    p = ap_ed[ap_ed["Year"].isin(HUB_YEARS_5)]
    n = len(HUB_YEARS_5)
    exp_tot = p.groupby("Exporter_ISO3")["Value_Real_USD"].sum() / n
    imp_tot = p.groupby("Importer_ISO3")["Value_Real_USD"].sum() / n
    exp_va = p[p["Processing_Form"].isin(VA_FORMS)].groupby("Exporter_ISO3")["Value_Real_USD"].sum() / n
    imp_va = p[p["Processing_Form"].isin(VA_FORMS)].groupby("Importer_ISO3")["Value_Real_USD"].sum() / n
    imp_raw = p[p["Processing_Form"].isin(RAW_FORMS)].groupby("Importer_ISO3")["Value_Real_USD"].sum() / n
    dy = p.groupby(["Exporter_ISO3", "Importer_ISO3"])["Value_Real_USD"].sum().reset_index()
    G = nx.DiGraph()
    G.add_weighted_edges_from(dy[["Exporter_ISO3", "Importer_ISO3", "Value_Real_USD"]].itertuples(index=False, name=None))
    pr = nx.pagerank(G, alpha=0.85, weight="weight")
    tot_imp = dy.groupby("Importer_ISO3")["Value_Real_USD"].transform("sum")
    dy["sh2"] = (dy["Value_Real_USD"] / tot_imp) ** 2
    imp_hhi = (dy.groupby("Importer_ISO3")["sh2"].sum() * 10000.0).to_dict()
    rows = []
    for c in sorted(set(exp_tot.index) | set(imp_tot.index)):
        x, m = float(exp_tot.get(c, 0.0)), float(imp_tot.get(c, 0.0))
        tot = x + m
        interm = 2.0 * min(x, m) / tot if tot > 0 else 0.0
        xva = 100.0 * float(exp_va.get(c, 0.0)) / x if x > 0 else 0.0
        mva = 100.0 * float(imp_va.get(c, 0.0)) / m if m > 0 else 0.0
        if tot >= 3e9 and interm >= 0.5 and xva - mva >= 10.0:
            role = "Two-Way Processing Hub"
        elif tot >= 3e9 and interm >= 0.5:
            role = "Two-Way Trader / Entrepôt"
        elif m > 0 and x / m < 0.33:
            role = "Net Consumer Sink"
        elif x > 0 and m / x < 0.33:
            role = "Net Exporter Source"
        else:
            role = "Mixed"
        rows.append({
            "ISO3": c, "Country": iso_name.get(c, c),
            "Annual_Exp_Real_USD_bn": round(x / 1e9, 4), "Annual_Imp_Real_USD_bn": round(m / 1e9, 4),
            "Annual_Turnover_Real_USD_bn": round(tot / 1e9, 4),
            "Intermediation_Ratio": round(interm, 4),
            "TwoWay_Min_XM_Real_USD_bn": round(min(x, m) / 1e9, 4),
            "Export_VA_Share_Pct": round(xva, 2), "Import_VA_Share_Pct": round(mva, 2),
            "Import_Raw_Share_Pct": round(100.0 * float(imp_raw.get(c, 0.0)) / m, 2) if m > 0 else 0.0,
            "Processing_Uplift_pp": round(xva - mva, 2),
            "PageRank_alpha085": round(float(pr.get(c, 0.0)), 6),
            "Import_HHI": round(float(imp_hhi.get(c, np.nan)), 1),
            "Network_Role": role,
        })
    df = pd.DataFrame(rows).sort_values("Annual_Turnover_Real_USD_bn", ascending=False).reset_index(drop=True)
    df["Rank_TwoWay_Min_XM"] = df["TwoWay_Min_XM_Real_USD_bn"].rank(ascending=False, method="min").astype(int)
    df["Rank_PageRank"] = df["PageRank_alpha085"].rank(ascending=False, method="min").astype(int)
    return df


# -----------------------------------------------------------------------------
# 7. FIGURE 1C CLEAN REGIONAL BLOCS (Spec)
# -----------------------------------------------------------------------------
def compute_fig1c_clean_blocs(ap_ed: pd.DataFrame, reg_df: pd.DataFrame) -> dict:
    bmap = dict(zip(reg_df["ISO3"], reg_df["Bloc_Canon"]))
    apb = ap_ed[["Year", "Exporter_ISO3", "Value_Real_USD"]].copy()
    apb["Bloc_Clean"] = apb["Exporter_ISO3"].map(bmap).fillna("Other / Oceanic Territories")
    apb["Bloc_6"] = np.where(apb["Bloc_Clean"].isin(["Eurasia & Post-Soviet", "Middle East & North Africa", "Sub-Saharan Africa", "Other / Oceanic Territories"]),
                             "Africa, MENA & Eurasia", apb["Bloc_Clean"])
    b8 = apb.groupby(["Year", "Bloc_Clean"])["Value_Real_USD"].sum().unstack(fill_value=0.0) / 1e9
    b6 = apb.groupby(["Year", "Bloc_6"])["Value_Real_USD"].sum().unstack(fill_value=0.0) / 1e9
    moved = apb[apb["Exporter_ISO3"].isin(MOVED_OUT_OF_SSA)].groupby("Year")["Value_Real_USD"].sum() / 1e9
    ssa23, tot23 = float(b8.loc[2023, "Sub-Saharan Africa"]), float(b8.loc[2023].sum())
    return {
        "verification_status": "VERIFIED_CLEAN_REGIONAL_BLOCS_EDIBLE99",
        "ssa_strict_2023_real2015_usd_bn_exact": round(ssa23, 4),
        "ssa_strict_2023_real2015_usd_bn_display": round(ssa23, 2),
        "ssa_strict_2023_share_of_global_pct": round(100.0 * ssa23 / tot23, 2),
        "moved_territories_2023_real2015_usd_bn": round(float(moved.get(2023, 0.0)), 4),
        "ssa_legacy_reconstruction_2023_real2015_usd_bn": round(ssa23 + float(moved.get(2023, 0.0)), 4),
        "africa_mena_eurasia_grouped_2023_real2015_usd_bn": round(float(b6.loc[2023, "Africa, MENA & Eurasia"]), 4),
        "global_2023_real2015_usd_bn": round(tot23, 4),
        "clean_bloc_real2015_usd_bn": {str(yr): {k: round(float(v), 4) for k, v in b8.loc[yr].items()} for yr in (1996, 2019, 2022, 2023, 2024)},
        "six_bloc_grouped_real2015_usd_bn": {str(yr): {k: round(float(v), 4) for k, v in b6.loc[yr].items()} for yr in (1996, 2019, 2022, 2023, 2024)},
    }


# -----------------------------------------------------------------------------
# 8. FIGURE 2 CPI-DEFLATED PERIOD AVERAGES (Spec)
# -----------------------------------------------------------------------------
def compute_fig2_real_periods(fixed_tax: dict[str, str], iso_name: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    cpi = load_cpi()
    mp = pd.read_parquet(MASTER_PANEL, columns=["Year", "Trade_Flow", "Reporter_ISO3", "HS6_Code", "Trade_Value_USD"])
    mp = mp[mp["Year"].between(1988, 2024) & (mp["Trade_Flow"] == "Export")].copy()
    mp["HS6_Code"] = mp["HS6_Code"].astype(str).str.zfill(6)
    mp = mp[mp["HS6_Code"].map(fixed_tax).fillna("NON-FOOD") != "NON-FOOD"]
    mp["Real"] = mp["Trade_Value_USD"] * (cpi[2015] / mp["Year"].map(cpi))
    rows, glob = [], {}
    for era, yrs in FIG2_ERAS.items():
        s = mp[mp["Year"].isin(list(yrs))]
        ny = len(list(yrs))
        by = s.groupby("Reporter_ISO3")[["Real", "Trade_Value_USD"]].sum() / ny
        gtot = float(by["Real"].sum())
        glob[era] = {"global_mean_annual_real2015_usd_bn": round(gtot / 1e9, 2),
                     "global_mean_annual_nominal_usd_bn": round(float(by["Trade_Value_USD"].sum()) / 1e9, 2),
                     "n_reporters": int(len(by))}
        by = by.sort_values("Real", ascending=False)
        for rk, (iso, r) in enumerate(by.iterrows(), start=1):
            rows.append({"Era": era, "ISO3": iso, "Country": iso_name.get(iso, iso), "Rank": rk,
                         "Mean_Annual_Real2015_USD_bn": round(float(r["Real"]) / 1e9, 4),
                         "Mean_Annual_Nominal_USD_bn": round(float(r["Trade_Value_USD"]) / 1e9, 4),
                         "Share_of_Global_Pct": round(100.0 * float(r["Real"]) / gtot, 3)})
    df = pd.DataFrame(rows)
    top = {era: df[df["Era"] == era].head(7)[["ISO3", "Mean_Annual_Real2015_USD_bn", "Share_of_Global_Pct"]].to_dict(orient="records") for era in FIG2_ERAS}
    return df, {"source": "UN Comtrade reporter-declared exports 1988-2024, fixed taxonomy (non-food excluded), CPI-U deflated to constant 2015 USD",
                "global_by_era": glob, "top7_by_era": top}


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    iso_inc, reg_df, iso_name, region_log = load_income_and_region_maps()
    fixed_tax, tax_log = load_fixed_master_taxonomy()
    neighbors = load_land_neighbors()

    ap_all = pd.read_parquet(PANEL_PARQUET, columns=["Year", "Exporter_ISO3", "Importer_ISO3", "HS92_Code", "Value_USD", "Value_Real_USD",
                                                     "Quantity_t", "Has_Qty", "Species_Group", "Processing_Form"])
    ap_all["Quantity_t"] = ap_all["Quantity_t"].where(ap_all["Has_Qty"], 0.0).fillna(0.0)
    ap_ed = ap_all[~ap_all["HS92_Code"].isin(NON_FOOD_HS92)].copy()
    keys = list(zip(ap_ed["Processing_Form"], ap_ed["Species_Group"]))
    for col, mode in (("Q_LWE", "edible"), ("Q_LWE_shell", "shell"), ("Q_LWE_excl", "excl")):
        fmap = {k: lwe_factor(k[0], k[1], mode) for k in set(keys)}
        ap_ed[col] = ap_ed["Quantity_t"].to_numpy() * np.array([fmap[k] for k in keys])

    print("[1/8] Edible annual series & LWE sensitivity ...")
    yt_df, yt_summary = compute_edible_yearly_and_lwe(ap_all, ap_ed)
    print("[2/8] Annual HS6 BACI FOB HIIT/VIIT ...")
    viit_df, viit_sp, viit_dir, viit_summary = compute_viit_annual_hs6(ap_all, ap_ed, iso_inc)
    print("[3/8] Net-import primary Exposure Index (N=175) ...")
    pop_df, pop_summary = compute_population_exposure_upgraded(ap_ed, iso_inc, reg_df)
    print("[4/8] Aligned 2019-2022 hub & neighbour-corridor dependence ...")
    hub_df, hub_summary = compute_hub_and_corridor_dependence(ap_ed, pop_df, iso_inc, iso_name, reg_df, neighbors)
    print("[5/8] Clean-bloc trophic asymmetry (wild / feed-adj / LWE) & HHI ...")
    trophic_df, hhi_df, trophic_summary = compute_trophic_and_hhi_upgraded(ap_ed, reg_df, iso_inc)
    print("[6/8] HS17/HS22 HHI validation incl. Alaska pollock ...")
    hhi_val_df, hhi_val_summary = compute_hs17_22_hhi_validation(fixed_tax, hhi_df)
    print("[7/8] Intermediation hubs & Figure 1C clean blocs ...")
    interm_df = compute_network_intermediation(ap_ed, iso_name)
    fig1c = compute_fig1c_clean_blocs(ap_ed, reg_df)
    print("[8/8] Figure 2 CPI-deflated period averages ...")
    fig2_df, fig2_summary = compute_fig2_real_periods(fixed_tax, iso_name)

    # ---------------- Internal consistency checks ----------------
    pv = viit_summary["primary"]
    t30 = pop_df[pop_df["In_Top30_Net"]]
    checks = {
        "exposure_175_rows": len(pop_df) == 175 and len(hub_df) == 175,
        "rank1_net_is_net_importer": bool(pop_df.iloc[0]["Dep_net"] > 0),
        "no_net_exporter_in_top30_net": bool((t30["Dep_net"] > 0).all()),
        "SYC_FJI_VUT_SLB_not_in_top30_net_lmic_cohort": not ({"SYC", "FJI", "VUT", "SLB"} & set(t30[t30["Is_Food_Deficit_LMIC_SIDS"]]["ISO3"])),
        "no_moved_territory_in_ssa": not region_log["residual_in_ssa_from_spec_list"],
        "non_food_codes_excluded": not (set(ap_ed["HS92_Code"]) & NON_FOOD_HS92),
        "edible_codes_99": ap_ed["HS92_Code"].nunique() == 99,
        "viit_pair_counted_once": viit_summary["duplicate_pair_year_hs6_rows"] == 0,
        "viit_shares_sum_100": abs(pv["hiit_pct"] + pv["viit_high_ns_pct"] + pv["viit_low_ns_pct"] + pv["viit_same_tier_pct"] - 100.0) < 0.05,
        "viit_overlap_le_total_trade": viit_summary["matched_two_way_share_of_total_trade_pct"] <= 100.0,
        "lwe_ordering_excl_le_shell": bool((yt_df["Indicative_LWE_ExclBivalves_Mt"] <= yt_df["Indicative_LWE_ShellOn_Mt"] + 1e-9).all()),
        "yearly_real_matches_panel": abs(float(yt_df["Value_real2015_bn"].sum()) * 1e9 - float(ap_ed["Value_Real_USD"].sum())) / float(ap_ed["Value_Real_USD"].sum()) < 1e-9,
        "trophic_global_export_import_tlq_balance": trophic_summary["tlq_export_import_balance_max_rel_error"] < 1e-9,
        "hub_shares_le_100": all(v["value_added_processed"]["hubs5_val_pct"] <= 100.0 for v in hub_summary["aggregate_hub_shares_2019_2022"].values()),
        "taxonomy_pollock_in_whitefish": len(tax_log["pollock_codes_in_whitefish"]) == 3,
        "entrepot_rule_applied": bool((pop_df.loc[pop_df["Is_HIC_Entrepot"], "Exp_Imp_Ratio_FAO"] >= ENTREPOT_EXP_IMP_RATIO).all()),
        "corridor_shares_sum_100": bool(((hub_df.loc[hub_df["Imp_Real_USD_M_4yr"] > 0, ["Neighbour_Border_Val_Share_Pct", "Regional_SameBloc_Val_Share_Pct",
                                                                                      "Distant_Hub_Val_Share_Pct", "Distant_Other_Val_Share_Pct"]].sum(axis=1) - 100.0).abs() < 1e-6).all()),
    }
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"Consistency checks failed: {failed}"

    # ---------------- Outputs ----------------
    yt_df.round(4).to_csv(OUT_DIR / "yearly_totals_edible99_lwe.csv", index=False)
    yt_df[["Year", "Value_real2015_bn", "Net_Product_Weight_Mt", "Net_Product_Weight_ExclBivalves_Mt", "Indicative_LWE_Mt",
           "Indicative_LWE_ShellOn_Mt", "Indicative_LWE_ExclBivalves_Mt", "Real_UV_2015_USD_per_kg", "Real_UV_LWE_2015_USD_per_kg",
           "Real_UV_LWE_ExclBiv_2015_USD_per_kg"]].round(4).to_csv(OUT_DIR / "lwe_sensitivity_series.csv", index=False)
    viit_df.to_csv(OUT_DIR / "viit_baci_annual_hs6.csv", index=False)
    viit_sp.to_csv(OUT_DIR / "greenaway_hiit_viit_baci_annual_hs6.csv", index=False)
    viit_dir.to_csv(OUT_DIR / "hub_directional_viit_asymmetry.csv", index=False)
    pop_df.round(5).to_csv(OUT_DIR / "population_exposure_summary.csv", index=False)
    hub_df.round(4).to_csv(OUT_DIR / "hub_dependence_summary.csv", index=False)
    trophic_df.round(5).to_csv(OUT_DIR / "trophic_transfer_summary.csv", index=False)
    hhi_df.to_csv(OUT_DIR / "species_export_hhi_edible99.csv", index=False)
    hhi_val_df.to_csv(OUT_DIR / "hs17_22_hhi_validation.csv", index=False)
    interm_df.to_csv(OUT_DIR / "intermediation_hubs_2019_2023.csv", index=False)
    interm_df.to_csv(OUT_DIR / "network_intermediation_2019_2023.csv", index=False)  # back-compat for figure script
    fig2_df.to_csv(OUT_DIR / "fig2_period_real2015_exports.csv", index=False)

    hubs_view = interm_df[interm_df["ISO3"].isin(PROCESSING_HUBS_5 + ["USA", "JPN", "KOR", "ESP", "FRA", "ITA", "NOR"])]
    claims_src = REPL_CLAIMS_JSON if REPL_CLAIMS_JSON.exists() else (V2_CLAIMS_JSON if V2_CLAIMS_JSON.exists() else None)
    econ_canonical = json.loads(ECON_LEDGER_JSON.read_text(encoding="utf-8")) if ECON_LEDGER_JSON.exists() else {}

    def _clean_json(obj):
        if isinstance(obj, dict):
            return {str(k): _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean_json(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            fv = float(obj)
            return None if (np.isnan(fv) or np.isinf(fv)) else fv
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    master = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": "One_Earth_v1_Replication",
            "script": str(SCRIPT_PATH.relative_to(PROJECT_ROOT)),
            "canonical_scripts": {
                "metrics_and_viit": "code/05_one_earth_metrics.py",
                "econometrics_p0_2": "code/06_one_earth_econometrics.py",
            },
            "edible_scope": "99 edible HS92 aquatic food codes (excluding non-food 030110 ornamental fish and 030760 terrestrial snails)",
            "regional_blocs_fixed": True,
            "primary_exposure_index": "Net-Import Exposure Index (Dep_net * Nut * Conc)",
            "all_assertions_passed": True,
            "econometrics_ledger_pointer": str(ECON_LEDGER_JSON.relative_to(PROJECT_ROOT)),
            "econometrics_ledger_synced": bool(econ_canonical),
        },
        "method_notes": {
            "Spec": "Fixed in-script taxonomy; non-food excluded; annual HS6 GHM HIIT/VIIT on BACI FOB (pairs once); HS17/22 HHI validation incl. pollock; intermediation index",
            "Spec": "Indicative LWE (1.0/2.5/2.0/1.8; bivalves 0.20; excl.-bivalve sensitivity); farmed salmon TL 2.8 and 3.0",
            "Spec": "Pacific SIDS, Caribbean SIDS, FLK and non-EU Europe moved out of Sub-Saharan Africa",
            "Spec": "Dep_net primary; rule-based HIC entrepôt classification (Exp/Imp>=0.30, >=0.50 sensitivity); Eq. (4) aligned 2019-2022; hub/neighbour-corridor decomposition; Fig 2 CPI-deflated",
        },
        "consistency_checks": checks,
        "taxonomy_fix_log": tax_log,
        "region_fix_log": region_log,
        "edible99_global_totals_and_lwe": yt_summary,
        "annual_hs6_hiit_viit": viit_summary,
        "figure_1c_clean_blocs": fig1c,
        "figure_2_real2015_periods": fig2_summary,
        "population_and_protein_at_risk": pop_summary,
        "processing_hub_and_corridor_dependence": hub_summary,
        "trophic_transfer_and_consolidation": trophic_summary,
        "hs17_22_hhi_validation": hhi_val_summary,
        "intermediation_hubs_2019_2023": hubs_view.to_dict(orient="records"),
        "econometrics_canonical": econ_canonical,
        "legacy_v2_baseline_reference": json.loads(claims_src.read_text(encoding="utf-8")) if claims_src else {},
    }
    (OUT_DIR / "one_earth_claims_ledger.json").write_text(
        json.dumps(_clean_json(master), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    # ---------------- Verification printout ----------------
    y = yt_summary
    print("\n=== ONE EARTH METRICS (one_earth_v1_metrics) — ALL CHECKS PASSED ===")
    print(f"Real value 1996->2023: ${y['real2015_1996_bn']}B -> ${y['real2015_2023_bn']}B ({y['real_growth_1996_2023_pct']:+}%) | non-food share 2023 {y['non_food_2023_share_pct']}%")
    print(f"Net weight: {y['net_weight_1996_Mt']} -> {y['net_weight_2023_Mt']} Mt ({y['net_weight_growth_1996_2023_pct']:+}%) | LWE(biv x0.2): {y['lwe_1996_Mt']} -> {y['lwe_2023_Mt']} Mt ({y['lwe_growth_1996_2023_pct']:+}%) | LWE shell-on {y['lwe_shell_on_growth_1996_2023_pct']:+}% | LWE excl biv {y['lwe_excl_bivalves_growth_1996_2023_pct']:+}%")
    print(f"Real UV: ${y['real_uv_1996_usd_per_kg']} -> ${y['real_uv_2023_usd_per_kg']}/kg ({y['real_uv_growth_1996_2023_pct']:+}%) | LWE UV {y['real_uv_lwe_growth_1996_2023_pct']:+}%")
    print(f"VIIT primary: {pv}")
    print(f"  thr10k1t VIIT={viit_summary['threshold_10k_1t']['viit_pct']} | 101-code VIIT={viit_summary['full_101_codes']['viit_pct']} | SxF={viit_summary['annual_species_x_form_product_definition']['viit_pct']} | SG cross-form={viit_summary['annual_species_group_cross_form']['viit_pct']} | legacy pooled={viit_summary['legacy_pooled_replication']}")
    print(f"SSA clean 2023: ${fig1c['ssa_strict_2023_real2015_usd_bn_display']}B ({fig1c['ssa_strict_2023_share_of_global_pct']}%) | legacy recon ${fig1c['ssa_legacy_reconstruction_2023_real2015_usd_bn']}B")
    print("SSA trophic:", json.dumps(trophic_summary["ssa_clean_vs_legacy"]))
    print("Income dMTL 2019-2023:", json.dumps(trophic_summary["income_2tier_delta_mtl_sensitivity"]["2019-2023"]))
    for k in ("primary_top30_net_lmics_sids", "primary_top15_net_lmics_sids", "primary_top30_net_hic", "sensitivity_top30_gross_lmics_sids_net_deficit"):
        v = pop_summary["cohorts"][k]
        print(f"  {k:48s} n={v['n_economies']:2d} pop={v['population_millions']:7.2f}M prot={v['fish_protein_supply_kt_yr']:7.1f}kt Nut={v['pop_weighted_fish_share_animal_protein_pct']:5.2f}% gDep={v['pop_weighted_gross_dep_pct']:5.2f}% nDep={v['pop_weighted_net_dep_pct']:5.2f}%")
    print("HIC in top30:", pop_summary["hic_in_top30_net"])
    print("Gross-top30 net exporters removed:", pop_summary["net_exporters_in_gross_top30_removed_by_net_index"])
    for k in ("global_all", "primary_top30_net_lmics_sids", "primary_top15_net_lmics_sids"):
        h = hub_summary["aggregate_hub_shares_2019_2022"][k]
        print(f"  {k:30s} VA={h['va_share_of_total_imports_val_pct']}%V/{h['va_share_of_total_imports_qty_pct']}%Q | VA hubs4={h['value_added_processed']['hubs4_val_pct']}%V/{h['value_added_processed']['hubs4_qty_pct']}%Q | VA CHN+THA={h['value_added_processed']['asian2_CHN_THA_val_pct']}% | VA POL+NLD={h['value_added_processed']['euro2_POL_NLD_val_pct']}% (${h['value_added_processed']['euro2_POL_NLD_real_usd_M']}M) | corridors={h['corridor_type_shares']}")
    print("Libya/Thailand:", json.dumps(hub_summary["libya_thailand_concentration_diagnostic"]))
    print("CF top30:", json.dumps(hub_summary["counterfactual_corridor_disruption"]["primary_top30_net_lmics_sids"]))
    print("CF top15:", json.dumps(hub_summary["counterfactual_corridor_disruption"]["primary_top15_net_lmics_sids"]))
    print("HS17/22 vs HS92 HHI:", json.dumps(hhi_val_summary["hs92_vs_hs17_22_comparison"]))
    print("Fig2 eras:", json.dumps(fig2_summary["global_by_era"]))
    print(hubs_view[["ISO3", "Annual_Turnover_Real_USD_bn", "Intermediation_Ratio", "TwoWay_Min_XM_Real_USD_bn", "Processing_Uplift_pp", "PageRank_alpha085", "Network_Role"]].to_string(index=False))


if __name__ == "__main__":
    main()
