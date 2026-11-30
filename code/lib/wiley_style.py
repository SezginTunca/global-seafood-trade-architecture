#!/usr/bin/env python3
"""
wiley_style.py
Shared publication stylesheet, Okabe-Ito semantic palettes, canonical labels,
microstate coordinates, and high-DPI PNG + vector PDF exporter for the
One Earth replication package.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from lib.paths import FIGURES_DIR, OUT_SOURCE_DATA_DIR, ensure_dir

MAIN_FIG_DIR = ensure_dir(FIGURES_DIR / "main")
SI_FIG_DIR = ensure_dir(FIGURES_DIR / "supplementary")

# -----------------------------------------------------------------------------
# Okabe-Ito Colorblind-Safe Palette
# -----------------------------------------------------------------------------
OKABE_ITO = {
    "black": "#000000",
    "blue": "#0072B2",
    "orange": "#E69F00",
    "bluish_green": "#009E73",
    "vermillion": "#D55E00",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "amber": "#CA8A04",
    "dark_slate": "#334155",
    "gray": "#7F7F7F",
    "light_gray": "#CBD5E1",
}

# 8 Distinct Geopolitical Bloc Colors
BLOC_COLORS = {
    "EU-27 & EFTA": "#0072B2",
    "East Asia & Pacific": "#E69F00",
    "North America": "#D55E00",
    "Latin America & Caribbean": "#009E73",
    "South Asia": "#56B4E9",
    "Eurasia & Post-Soviet": "#334155",
    "Middle East & North Africa": "#CC79A7",
    "Sub-Saharan Africa & RoW": "#CA8A04",
    "Africa, MENA & Eurasia": "#CC79A7",
}

BLOC_SHORT = {
    "EU-27 & EFTA": "EU & EFTA",
    "East Asia & Pacific": "East Asia/Pac",
    "North America": "N. America",
    "Latin America & Caribbean": "Lat. America",
    "South Asia": "South Asia",
    "Eurasia & Post-Soviet": "Eurasia",
    "Middle East & North Africa": "MENA",
    "Sub-Saharan Africa & RoW": "SSA & RoW",
}

# Exact 7 Harmonized BACI HS92 Processing Forms
PROCESSING_COLORS = {
    "Frozen": "#0072B2",
    "Fresh / Chilled": "#56B4E9",
    "Fillet & Meat": "#009E73",
    "Prepared / Preserved / Canned": "#E69F00",
    "Smoked / Cured / Dried / Salted": "#CC79A7",
    "Live": "#D55E00",
    "Roes, Livers & Flours": "#7F7F7F",
}

SPECIES_COLORS = {
    "Atlantic & Pacific Salmon": "#D55E00",
    "Shrimp & Prawns": "#E69F00",
    "Cod, Hake, Pollock & Whitefish": "#0072B2",
    "Bluefin Tuna & Major Tunas": "#56B4E9",
    "Crabs, Lobsters & Other Crustaceans": "#CC79A7",
    "Squid, Cuttlefish & Octopus": "#334155",
    "Herring, Sardines & Small Pelagics": "#009E73",
    "European Seabass": "#CA8A04",
    "Other Marine & Freshwater Finfish": "#7F7F7F",
}

# Canonical sovereign / territory English display names
COUNTRY_LABELS = {
    "USA": "United States",
    "CHN": "China",
    "NOR": "Norway",
    "ECU": "Ecuador",
    "CHL": "Chile",
    "VNM": "Vietnam",
    "IND": "India",
    "RUS": "Russia",
    "CAN": "Canada",
    "THA": "Thailand",
    "POL": "Poland",
    "NLD": "Netherlands",
    "IDN": "Indonesia",
    "JPN": "Japan",
    "KOR": "South Korea",
    "ESP": "Spain",
    "FRA": "France",
    "ITA": "Italy",
    "DEU": "Germany",
    "GBR": "United Kingdom",
    "DNK": "Denmark",
    "SWE": "Sweden",
    "ISL": "Iceland",
    "PER": "Peru",
    "MEX": "Mexico",
    "BRA": "Brazil",
    "MAR": "Morocco",
    "SYC": "Seychelles",
    "BTN": "Bhutan",
    "ZMB": "Zambia",
    "FJI": "Fiji",
    "RWA": "Rwanda",
    "CIV": "Côte d'Ivoire",
    "WSM": "Samoa",
    "SWZ": "Eswatini",
    "BHS": "Bahamas",
    "MAC": "Macao SAR",
    "HKG": "Hong Kong SAR",
    "LBY": "Libya",
    "BFA": "Burkina Faso",
    "VUT": "Vanuatu",
    "KNA": "St. Kitts & Nevis",
    "CPV": "Cabo Verde",
    "STP": "São Tomé & Príncipe",
    "MDV": "Maldives",
    "MUS": "Mauritius",
    "COM": "Comoros",
    "KIR": "Kiribati",
    "TON": "Tonga",
    "TUR": "Türkiye",
}

NAME_NORMALIZER = {
    "Viet Nam": "Vietnam",
    "USA": "United States",
    "United States of America": "United States",
    "Russian Federation": "Russia",
    "Russian Fed.": "Russia",
    "Rep. of Korea": "South Korea",
    "Republic of Korea": "South Korea",
    "China, Hong Kong SAR": "Hong Kong SAR",
    "China, Macao SAR": "Macao SAR",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Saint Kitts and Nevis": "St. Kitts & Nevis",
    "Turkey": "Türkiye",
}

# Coordinates (lon, lat) for SIDS / microstates missing or tiny in Natural Earth
MICROSTATE_COORDS = {
    "SYC": (55.49, -4.68),    # Seychelles
    "FJI": (178.06, -17.71),  # Fiji
    "WSM": (-172.10, -13.76), # Samoa
    "BHS": (-77.39, 25.03),   # Bahamas
    "MAC": (113.54, 22.19),   # Macao SAR
    "HKG": (114.17, 22.32),   # Hong Kong SAR
    "VUT": (166.96, -15.38),  # Vanuatu
    "KNA": (-62.78, 17.36),   # St. Kitts & Nevis
    "MDV": (73.22, 3.20),     # Maldives
    "MUS": (57.55, -20.35),   # Mauritius
    "COM": (43.33, -11.65),   # Comoros
    "CPV": (-23.60, 15.12),   # Cabo Verde
    "STP": (6.61, 0.19),      # Sao Tome & Principe
    "KIR": (173.00, 1.33),    # Kiribati
    "FSM": (150.55, 7.42),    # Micronesia
    "MHL": (171.18, 7.13),    # Marshall Islands
    "TON": (-175.20, -21.18), # Tonga
    "TUV": (177.65, -7.11),   # Tuvalu
    "PYF": (-149.41, -17.68), # French Polynesia
    "ATG": (-61.80, 17.06),   # Antigua & Barbuda
    "BRB": (-59.54, 13.19),   # Barbados
    "GRD": (-61.68, 12.12),   # Grenada
    "LCA": (-60.98, 13.91),   # St. Lucia
    "VCT": (-61.29, 13.25),   # St. Vincent & Grenadines
    "BHR": (50.56, 26.07),    # Bahrain
    "MLT": (14.38, 35.94),    # Malta
    "SGP": (103.82, 1.35),    # Singapore
}

# Official US BLS CPI-U annual means (CUUR0000SA0, extending config CSV to 1988)
CPI_U_PRE95 = {
    1988: 118.300,
    1989: 124.000,
    1990: 130.700,
    1991: 136.200,
    1992: 140.300,
    1993: 144.500,
    1994: 148.200,
}


def canon_country(name_or_iso: str) -> str:
    s = str(name_or_iso).strip()
    if s in COUNTRY_LABELS:
        return COUNTRY_LABELS[s]
    return NAME_NORMALIZER.get(s, s)


def map_bloc_canonical(raw_bloc: str) -> str:
    s = str(raw_bloc).strip()
    if "EU-27" in s or "EFTA" in s:
        return "EU-27 & EFTA"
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
    return "Sub-Saharan Africa & RoW"


def set_wiley_style():
    """Applies unified One Earth publication Matplotlib styling."""
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.75,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.dpi": 600,
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_panel_label(ax, label: str, x: float = -0.11, y: float = 1.07):
    """Places bold lowercase panel identifier outside top-left axes corner."""
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=11.5, fontweight="bold", va="top", ha="left", color="#000000"
    )


def style_map_axes(ax):
    """Clean cartographic frame without ticks."""
    ax.set_facecolor("#F8FAFC")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.75)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def save_wiley_figure(fig, stem: str, subdir: str = "main", source_df=None):
    """Saves 600 DPI PNG + Vector PDF inside repository/figures/{subdir} and writes SourceData CSV to external DATA_HOME."""
    out_dir = ensure_dir(FIGURES_DIR / subdir)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[Saved] figures/{subdir}/{stem}.png (600 DPI) & {stem}.pdf")

    if source_df is not None:
        ensure_dir(OUT_SOURCE_DATA_DIR)
        csv_path = OUT_SOURCE_DATA_DIR / f"{stem}_SourceData.csv"
        source_df.to_csv(csv_path, index=False)
        print(f"   -> source data: {csv_path}")
