#!/usr/bin/env python3
"""
02_build_one_earth_figures.py
Generates all 6 Main Figures (Figure_1..Figure_6) and all 10 Supplemental Figures
(Figure_S1..Figure_S10) to strict Cell Press / One Earth specifications:
  - Exact double-column width: 174 mm (6.8504 inches)
  - Main Figures: 600 DPI RGB PNG + 300 DPI RGB LZW TIFF + Vector PDF
  - Supplemental Figures: 400 DPI RGB PNG + Vector PDF (figures/supplementary/)
  - Cell Press typography: bold UPPERCASE panel labels (A, B, C, ...),
    clean sans-serif (Arial/Helvetica/DejaVu Sans), Okabe-Ito colorblind-safe palette.
  - Reads inputs via lib.paths; writes figure files strictly under
    repository/figures/main/ and repository/figures/supplementary/.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image
from pyproj import Transformer
from shapely.affinity import translate

# -----------------------------------------------------------------------------
# Paths (Read-Only Data Roots -> Write-Only Figure Outputs)
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.paths import FIGURES_DIR, OUT_BASE, REPO_ROOT, WORKSPACE_ROOT, resolve_input
PROJECT_ROOT = WORKSPACE_ROOT or REPO_ROOT
from lib.wiley_style import (
    BLOC_COLORS as _BASE_BLOC_COLORS,
    BLOC_SHORT as _BASE_BLOC_SHORT,
    MICROSTATE_COORDS,
    OKABE_ITO,
    PROCESSING_COLORS,
    SPECIES_COLORS,
    canon_country,
)

NON_FOOD_HS92 = {"030110", "030760"}
NON_FOOD_HS_ALL = {"030110", "030111", "030119", "030760", "160558"}

BLOC_COLORS = dict(_BASE_BLOC_COLORS)
BLOC_COLORS.update({
    "Europe (EU-27, EFTA & Other)": _BASE_BLOC_COLORS["EU-27 & EFTA"],
    "Sub-Saharan Africa": _BASE_BLOC_COLORS["Sub-Saharan Africa & RoW"],
    "Other / Oceanic Territories": "#94A3B8",
})
BLOC_SHORT = dict(_BASE_BLOC_SHORT)
BLOC_SHORT.update({
    "Europe (EU-27, EFTA & Other)": "Europe",
    "Sub-Saharan Africa": "Sub-Sah. Africa",
    "Other / Oceanic Territories": "Other Terr.",
})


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

FIG_MAIN_DIR = FIGURES_DIR / "main"
FIG_SI_DIR = FIGURES_DIR / "supplementary"
ONE_EARTH_DATA_DIR = OUT_BASE / "one_earth"
ECON_DATA_DIR = ONE_EARTH_DATA_DIR / "econometrics"

# Exact Cell Press double-column width: 174 mm
WIDTH_MM = 174.0
WIDTH_IN = WIDTH_MM / 25.4  # 6.850393700787402 inches


def _in(*cands: str, desc: str = "") -> Path:
    return resolve_input(*cands, description=desc)


def _panel_parquet() -> Path:
    return _in("derived/analysis_panel_v2.parquet", "data/derived/analysis_panel_v2.parquet", desc="analysis_panel_v2.parquet")


def _master_parquet() -> Path:
    return _in("derived/master_global_bilateral_panel.parquet", "data/derived/master_global_bilateral_panel.parquet", desc="master_global_bilateral_panel.parquet")


def _geo_110m() -> Path:
    return _in("derived/ne_110m_admin_0_countries.geojson", "data/derived/ne_110m_admin_0_countries.geojson", desc="ne_110m_admin_0_countries.geojson")


def _geo_50m() -> Path:
    return _in("derived/ne_50m_admin_0_countries.geojson", "data/derived/ne_50m_admin_0_countries.geojson", desc="ne_50m_admin_0_countries.geojson")


# -----------------------------------------------------------------------------
# Cell Press / One Earth Unified Styling & Strict Exporters
# -----------------------------------------------------------------------------
def set_cell_style():
    """Applies Cell Press / One Earth print-ready styling calibrated for 174 mm width."""
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.5,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "axes.labelpad": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.78,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.06, fontsize: float = 9.8):
    """Places bold UPPERCASE Cell Press panel letter outside top-left of axes."""
    ax.text(
        x, y, label.upper(),
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#000000",
    )


def style_map_axes(ax, bg: str = "#F4F8FB"):
    """Clean cartographic frame without ticks."""
    ax.set_facecolor(bg)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def save_one_earth_figure(fig: plt.Figure, stem: str, is_main: bool = True):
    """
    Exports figure at EXACT 174 mm width (no bbox_inches='tight' distortion):
      - Main figures: 600 DPI RGB PNG, 300 DPI RGB LZW TIFF, Vector PDF
      - SI figures:   400 DPI RGB PNG, Vector PDF
    """
    out_dir = FIG_MAIN_DIR if is_main else FIG_SI_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save Vector PDF
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", facecolor="#FFFFFF")

    # Render PNG cleanly as RGB
    png_dpi = 600 if is_main else 400
    buf_png = io.BytesIO()
    fig.savefig(buf_png, format="png", dpi=png_dpi, facecolor="#FFFFFF")
    buf_png.seek(0)
    im_png = Image.open(buf_png).convert("RGB")
    png_path = out_dir / f"{stem}.png"
    im_png.save(png_path, format="PNG", dpi=(png_dpi, png_dpi))
    w_px, h_px = im_png.size
    w_mm = w_px / png_dpi * 25.4

    if is_main:
        buf_tif = io.BytesIO()
        fig.savefig(buf_tif, format="png", dpi=300, facecolor="#FFFFFF")
        buf_tif.seek(0)
        im_tif = Image.open(buf_tif).convert("RGB")
        tif_path = out_dir / f"{stem}.tiff"
        im_tif.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
        tw, th = im_tif.size
        print(f"[Saved MAIN] {stem}: PNG {w_px}x{h_px} @ {png_dpi} DPI ({w_mm:.2f} mm), TIFF {tw}x{th} @ 300 DPI RGB-LZW, PDF")
    else:
        print(f"[Saved SI]   {stem}: PNG {w_px}x{h_px} @ {png_dpi} DPI ({w_mm:.2f} mm), PDF")

    plt.close(fig)


# =============================================================================
# FIGURE 1: EXPANSION, CONCENTRATION, REGIONAL BLOCS & UNIT-VALUE TIERS
# =============================================================================
def build_figure_1():
    set_cell_style()
    tot = pd.read_csv(ONE_EARTH_DATA_DIR / "yearly_totals_edible99_lwe.csv")
    hhi = pd.read_csv(ONE_EARTH_DATA_DIR / "species_export_hhi_edible99.csv")
    reg = pd.read_csv(_in("config/country_region_mapping.csv"))[["ISO3", "Geopolitical_Bloc"]].drop_duplicates("ISO3")
    reg["ISO3"] = reg["ISO3"].astype(str).str.strip()
    reg["Bloc_Canon"] = reg["Geopolitical_Bloc"].map(map_bloc_canonical)

    df = pd.read_parquet(
        _panel_parquet(),
        columns=["Year", "Exporter_ISO3", "HS92_Code", "Processing_Form", "Value_USD", "Value_Real_USD", "Quantity_t", "Has_Qty"],
    )
    df = df[~df["HS92_Code"].isin(NON_FOOD_HS92)].copy()

    # Panel C: Clean Regional Blocs with dedicated Sub-Saharan Africa ($4.52B in 2023)
    df_b = df.merge(reg[["ISO3", "Bloc_Canon"]], left_on="Exporter_ISO3", right_on="ISO3", how="left")
    df_b["Bloc_Plot"] = np.where(
        df_b["Bloc_Canon"].isin(["Eurasia & Post-Soviet", "Middle East & North Africa", "Other / Oceanic Territories"]),
        "Eurasia & MENA",
        df_b["Bloc_Canon"].fillna("Eurasia & MENA"),
    )
    bloc_yr = df_b.groupby(["Year", "Bloc_Plot"])["Value_Real_USD"].sum().unstack(fill_value=0) / 1e9

    # Panel D: Unit-value trajectories (99 edible codes)
    df_q = df[df["Has_Qty"]].copy()
    yr_nom_uv = df_q.groupby("Year")["Value_USD"].sum() / (df_q.groupby("Year")["Quantity_t"].sum() * 1000.0)
    va_forms = {"Fillet & Meat", "Prepared / Preserved / Canned", "Smoked / Cured / Dried / Salted"}
    bulk_forms = {"Frozen", "Fresh / Chilled"}
    df_va = df_q[df_q["Processing_Form"].isin(va_forms)]
    df_bk = df_q[df_q["Processing_Form"].isin(bulk_forms)]
    va_uv = df_va.groupby("Year")["Value_Real_USD"].sum() / (df_va.groupby("Year")["Quantity_t"].sum() * 1000.0)
    bk_uv = df_bk.groupby("Year")["Value_Real_USD"].sum() / (df_bk.groupby("Year")["Quantity_t"].sum() * 1000.0)

    fig = plt.figure(figsize=(WIDTH_IN, 5.25))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.085, right=0.985, top=0.945, bottom=0.085, wspace=0.42, hspace=0.33)
    axes = np.array([
        [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
    ])

    # --- Panel A: Value & Net Product Weight (+ Indicative LWE) ---
    ax = axes[0, 0]
    add_panel_label(ax, "A", x=-0.22, y=1.04)
    ax.axvspan(2023.4, 2024.7, color="#F1F5F9", zorder=0)
    l1, = ax.plot(
        tot["Year"], tot["Value_real2015_bn"], color=OKABE_ITO["blue"],
        linewidth=1.55, marker="o", markersize=2.3, label="Real value (2015 USD bn, left)",
    )
    ax.set_ylabel("Real Trade Value (2015 USD bn)", fontweight="semibold", color=OKABE_ITO["blue"])
    ax.tick_params(axis="y", labelcolor=OKABE_ITO["blue"])
    ax.set_ylim(0, 172)
    ax.set_xlim(1994.4, 2024.8)
    ax.set_xlabel("Year", fontweight="semibold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(OKABE_ITO["bluish_green"])
    ax2.spines["right"].set_linewidth(0.65)
    ax2.grid(False)
    l2, = ax2.plot(
        tot["Year"], tot["Net_Product_Weight_Mt"], color=OKABE_ITO["bluish_green"],
        linewidth=1.4, linestyle="--", marker="s", markersize=2.0, label="Net product weight (Mt, right)",
    )
    l3, = ax2.plot(
        tot["Year"], tot["Indicative_LWE_Mt"], color="#0F766E",
        linewidth=1.0, linestyle=":", alpha=0.82, label="Indicative LWE (Mt, right)",
    )
    ax2.set_ylabel("Traded Weight / LWE (Mt)", fontweight="semibold", color=OKABE_ITO["bluish_green"])
    ax2.tick_params(axis="y", labelcolor=OKABE_ITO["bluish_green"])
    ax2.set_ylim(0, 66)

    peak_row = tot.loc[tot["Value_real2015_bn"].idxmax()]
    peak_yr, peak_val = int(peak_row["Year"]), float(peak_row["Value_real2015_bn"])
    peak_qty_row = tot.loc[tot["Net_Product_Weight_Mt"].idxmax()]
    peak_qty_yr, peak_qty = int(peak_qty_row["Year"]), float(peak_qty_row["Net_Product_Weight_Mt"])

    ax.annotate(
        f"{peak_yr} real peak:\n${peak_val:.1f}B",
        xy=(peak_yr, peak_val), xytext=(2011.5, 152),
        fontsize=6.0, fontweight="bold", color=OKABE_ITO["blue"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=0.75, shrinkB=2.5),
    )
    ax2.annotate(
        f"{peak_qty_yr} net wt:\n{peak_qty:.1f} Mt",
        xy=(peak_qty_yr, peak_qty), xytext=(2016.0, 21.0),
        fontsize=5.9, fontweight="bold", color=OKABE_ITO["bluish_green"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["bluish_green"], lw=0.75, shrinkB=2.5),
    )
    ax.text(2024.0, 44, "2024*\nPrelim.", fontsize=4.85, color="#64748B", ha="center", va="center", style="italic")
    ax.legend(
        [l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
        loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=5.25, handlelength=1.55, borderpad=0.26, labelspacing=0.22,
    )

    # --- Panel B: Export HHI Concentration (99 edible codes) ---
    ax = axes[0, 1]
    add_panel_label(ax, "B", x=-0.24, y=1.04)
    sp_order = [
        ("Atlantic & Pacific Salmon", "Salmon", 1.65, SPECIES_COLORS["Atlantic & Pacific Salmon"]),
        ("European Seabass", "Eur. Seabass", 1.35, SPECIES_COLORS["European Seabass"]),
        ("Shrimp & Prawns", "Shrimp & Prawns", 1.35, SPECIES_COLORS["Shrimp & Prawns"]),
        ("Crabs, Lobsters & Other Crustaceans", "Crabs & Lobsters", 1.15, SPECIES_COLORS["Crabs, Lobsters & Other Crustaceans"]),
        ("Cod, Hake & Identified Whitefish (excl. HS92 uncoded pollock)", "Cod & Hake*", 1.15, SPECIES_COLORS["Cod, Hake, Pollock & Whitefish"]),
        ("Squid, Cuttlefish & Octopus", "Cephalopods", 1.05, SPECIES_COLORS["Squid, Cuttlefish & Octopus"]),
    ]
    for sp_key, lbl, lw, col in sp_order:
        sub = hhi[hhi["Species_Group"] == sp_key].sort_values("Year")
        ax.plot(sub["Year"], sub["Export_HHI"], color=col, linewidth=lw, label=lbl)

    ax.axhline(1500, color="#64748B", linestyle="--", linewidth=0.75)
    ax.axhline(2500, color="#DC2626", linestyle=":", linewidth=0.80)
    ax.text(1995.2, 2545, "High (2,500)", fontsize=6.1, color="#B91C1C", va="bottom", ha="left", fontweight="semibold")
    ax.text(
        2003.1, 1555, "Moderate (1,500)", fontsize=5.65, color="#475569", va="bottom", ha="center",
        bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.90),
    )
    ax.set_ylim(450, 3020)
    ax.set_xlim(1994.6, 2024.6)
    ax.set_xlabel("Year", fontweight="semibold")
    ax.set_ylabel("Exporter HHI (0–10,000)", fontweight="semibold")
    ax.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=5.5, columnspacing=0.75, handlelength=1.35, borderpad=0.30,
    )

    # --- Panel C: Clean Regional Bloc Real Export Value (Dedicated Sub-Saharan Africa) ---
    ax = axes[1, 0]
    add_panel_label(ax, "C", x=-0.22, y=1.04)
    blocs_plot = [
        ("Europe (EU-27, EFTA & Other)", "Europe", BLOC_COLORS["Europe (EU-27, EFTA & Other)"]),
        ("East Asia & Pacific", "East Asia & Pacific", BLOC_COLORS["East Asia & Pacific"]),
        ("Latin America & Caribbean", "Lat. America & Carib.", BLOC_COLORS["Latin America & Caribbean"]),
        ("North America", "North America", BLOC_COLORS["North America"]),
        ("Eurasia & MENA", "Eurasia & MENA", OKABE_ITO["reddish_purple"]),
        ("South Asia", "South Asia", BLOC_COLORS["South Asia"]),
        ("Sub-Saharan Africa", "Sub-Saharan Africa", OKABE_ITO["dark_slate"]),
    ]
    for b_key, b_lbl, b_col in blocs_plot:
        if b_key in bloc_yr.columns:
            lw_b = 1.55 if b_key == "Sub-Saharan Africa" else 1.35
            ls_b = "--" if b_key == "Sub-Saharan Africa" else "-"
            ax.plot(bloc_yr.index, bloc_yr[b_key], color=b_col, linewidth=lw_b, linestyle=ls_b, label=b_lbl)
    ax.set_xlabel("Year", fontweight="semibold")
    ax.set_ylabel("Real Export Value (2015 USD bn)", fontweight="semibold")
    ax.set_xlim(1994.6, 2024.6)
    ax.set_ylim(0, 57.5)
    ax.legend(
        loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=5.2, columnspacing=0.60, handlelength=1.45, borderpad=0.28, labelspacing=0.24,
    )

    # --- Panel D: Real Unit Value & Processing Tier Divergence ---
    ax = axes[1, 1]
    add_panel_label(ax, "D", x=-0.24, y=1.04)
    ax.plot(va_uv.index, va_uv.values, color=OKABE_ITO["bluish_green"], linewidth=1.55, label="Processed: Fillets, Canned & Smoked (Real)")
    ax.plot(tot["Year"], tot["Real_UV_2015_USD_per_kg"], color=OKABE_ITO["blue"], linewidth=1.65, label="Global Weighted Mean Real UV (2015 USD/kg)")
    ax.plot(bk_uv.index, bk_uv.values, color=OKABE_ITO["reddish_purple"], linewidth=1.35, label="Primary Bulk: Fresh & Frozen Whole (Real)")
    ax.plot(yr_nom_uv.index, yr_nom_uv.values, color=OKABE_ITO["orange"], linewidth=1.25, linestyle="--", label="Global Weighted Mean Nominal UV (Current)")

    uv_96 = float(tot.loc[tot["Year"] == 1996, "Real_UV_2015_USD_per_kg"].iloc[0])
    uv_23 = float(tot.loc[tot["Year"] == 2023, "Real_UV_2015_USD_per_kg"].iloc[0])
    uv_chg = (uv_23 - uv_96) / uv_96 * 100.0
    ax.annotate(
        f"{uv_chg:+.1f}% Real UV\n(1996–2023)",
        xy=(2023, uv_23), xytext=(2014.5, 2.15),
        fontsize=6.2, fontweight="bold", color=OKABE_ITO["blue"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=0.75, shrinkB=2.5),
    )
    ax.set_xlabel("Year", fontweight="semibold")
    ax.set_ylabel("FOB Unit Value (USD/kg)", fontweight="semibold")
    ax.set_xlim(1994.6, 2024.6)
    ax.set_ylim(1.4, 8.75)
    ax.legend(
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=5.55, handlelength=1.5, borderpad=0.32,
    )

    save_one_earth_figure(fig, "Figure_1", is_main=True)


# =============================================================================
# FIGURE 2: MULTI-PERIOD CARTOGRAPHIC EVOLUTION (1988–2024)
# =============================================================================
def build_figure_2():
    set_cell_style()
    world = gpd.read_file(_geo_110m())
    iso_col = "ADM0_A3" if "ADM0_A3" in world.columns else "ISO_A3"
    world["ISO3"] = world[iso_col].astype(str).str.upper()

    mp = pd.read_parquet(
        _master_parquet(),
        columns=["Year", "Trade_Flow", "Reporter_ISO3", "Partner_ISO3", "HS6_Code", "Trade_Value_USD"],
    )
    mp = mp[(mp["Year"].between(1988, 2024)) & (mp["Trade_Flow"] == "Export") & (~mp["HS6_Code"].astype(str).isin(NON_FOOD_HS_ALL))].copy()
    # Deflate to constant 2015 USD using official BLS CPI-U (CUUR0000SA0, 1988-2024)
    cpi_df = pd.read_csv(_in("config/deflators/us_cpi_u_annual.csv", "deflators/us_cpi_u_annual.csv"))
    cpi_map = dict(zip(cpi_df["year"].astype(int), cpi_df["cpi_u"].astype(float)))
    cpi_map.update({1988: 118.3, 1989: 124.0, 1990: 130.7, 1991: 136.2, 1992: 140.3, 1993: 144.5, 1994: 148.2})
    cpi_2015 = cpi_map[2015]
    mp["Trade_Value_Real_USD"] = mp["Trade_Value_USD"] * (cpi_2015 / mp["Year"].map(cpi_map))

    hub_coords = {
        "NOR": (8.5, 61.0, "Norway"),
        "CHN": (104.2, 35.8, "China"),
        "USA": (-98.6, 39.8, "United States"),
        "JPN": (138.3, 36.2, "Japan"),
        "CHL": (-71.5, -34.0, "Chile"),
        "IND": (78.9, 20.6, "India"),
        "VNM": (108.3, 14.1, "Vietnam"),
        "NLD": (5.3, 52.1, "Netherlands"),
        "ECU": (-78.2, -1.8, "Ecuador"),
        "RUS": (65.0, 58.0, "Russia"),
        "CAN": (-106.3, 56.1, "Canada"),
        "THA": (101.0, 15.9, "Thailand"),
        "DNK": (9.5, 56.3, "Denmark"),
        "ESP": (-3.7, 40.5, "Spain"),
        "DEU": (10.5, 51.2, "Germany"),
        "KOR": (127.8, 35.9, "South Korea"),
    }

    eras = [
        {"tag": "A", "label": "1988–2000: Pre-WTO Regionalization", "years": list(range(1988, 2001)), "targets": ["NOR", "USA", "CAN", "THA", "JPN", "DNK"]},
        {"tag": "B", "label": "2001–2008: China WTO Accession", "years": list(range(2001, 2009)), "targets": ["CHN", "NOR", "THA", "CAN", "USA", "CHL"]},
        {"tag": "C", "label": "2009–2019: Aquaculture & Processing", "years": list(range(2009, 2020)), "targets": ["CHN", "NOR", "THA", "VNM", "CHL", "USA", "ECU"]},
        {"tag": "D", "label": "2020–2024: Polycrisis & Sanctions", "years": list(range(2020, 2025)), "targets": ["CHN", "NOR", "ECU", "VNM", "CHL", "RUS", "USA"]},
    ]

    fig = plt.figure(figsize=(WIDTH_IN, 4.75))
    gs = gridspec.GridSpec(
        2, 3, figure=fig, width_ratios=[1, 1, 0.042],
        left=0.015, right=0.920, top=0.935, bottom=0.020, wspace=0.045, hspace=0.15,
    )
    ax_list = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    cax = fig.add_subplot(gs[:, 2])

    vmax = 20.0
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]

    for ax, era in zip(ax_list, eras):
        yrs = era["years"]
        n_yr = len(yrs)
        sub = mp[mp["Year"].isin(yrs)]
        c_agg = sub.groupby("Reporter_ISO3")["Trade_Value_Real_USD"].sum().reset_index()
        c_agg["Annual_B"] = (c_agg["Trade_Value_Real_USD"] / 1e9) / n_yr
        c_agg["Cum_B"] = c_agg["Trade_Value_Real_USD"] / 1e9
        tot_ann = c_agg["Annual_B"].sum()
        tot_cum = c_agg["Cum_B"].sum()

        c_geo = c_agg.copy()
        c_geo["Geo_ISO3"] = c_geo["Reporter_ISO3"].replace({"S19": "TWN"})
        c_geo = c_geo.groupby("Geo_ISO3", as_index=False)[["Annual_B", "Cum_B"]].sum()

        w_era = world.merge(c_geo, left_on="ISO3", right_on="Geo_ISO3", how="left")
        w_era["Annual_B"] = w_era["Annual_B"].fillna(0.0)

        style_map_axes(ax, bg="#F8FAFC")
        world.plot(ax=ax, color="#E2E8F0", edgecolor="#FFFFFF", linewidth=0.25, zorder=1)
        w_era[w_era["Annual_B"] > 0].plot(
            column="Annual_B", ax=ax, cmap="YlGnBu", edgecolor="#94A3B8", linewidth=0.25, vmin=0, vmax=vmax, zorder=2
        )

        corr = sub.groupby(["Reporter_ISO3", "Partner_ISO3"])["Trade_Value_Real_USD"].sum().reset_index()
        corr["Ann_B"] = (corr["Trade_Value_Real_USD"] / 1e9) / n_yr
        corr = corr[corr["Reporter_ISO3"] != corr["Partner_ISO3"]].sort_values("Ann_B", ascending=False).head(15)
        max_c = corr["Ann_B"].max() if len(corr) else 1.0
        for _, r in corr.iterrows():
            s, d = str(r["Reporter_ISO3"]), str(r["Partner_ISO3"])
            if s in hub_coords and d in hub_coords:
                x0, y0, _ = hub_coords[s]
                x1, y1, _ = hub_coords[d]
                dx = x1 - x0
                rad = 0.22 if dx >= 0 else -0.22
                if abs(dx) > 180:
                    rad = -rad
                lw = float(np.clip((r["Ann_B"] / max_c) * 1.8 + 0.45, 0.45, 2.25))
                ax.add_patch(
                    FancyArrowPatch(
                        (x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                        color=OKABE_ITO["blue"], alpha=0.60, linewidth=lw,
                        arrowstyle="-|>", mutation_scale=5.5, zorder=5,
                    )
                )

        offsets = {
            "NOR": (-10, 9), "DNK": (16, -5), "CHL": (16, -2), "ECU": (-18, -3),
            "JPN": (13, -6), "VNM": (18, -6), "THA": (-16, -2), "CAN": (-2, 10),
            "USA": (-4, 8.5), "CHN": (0, 8.5), "RUS": (0, 9.5),
        }
        for iso in era["targets"]:
            if iso in hub_coords:
                x, y, nm = hub_coords[iso]
                ax.plot(x, y, marker="o", markersize=2.8, color=OKABE_ITO["vermillion"], markeredgecolor="#FFFFFF", markeredgewidth=0.6, zorder=8)
                ox, oy = offsets.get(iso, (0, 7.5))
                ax.text(x + ox, y + oy, nm, fontsize=5.8, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=10, path_effects=halo, parse_math=False)

        ax.set_xlim(-180, 178)
        ax.set_ylim(-57, 82)
        ax.set_aspect("auto")

        # parse_math=False prevents matplotlib interpreting twin '$' signs as mathtext
        ax.text(0.0, 1.025, era["tag"], transform=ax.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left", parse_math=False)
        ax.text(
            0.062, 1.028, f"{era['label']}  (${tot_cum:,.0f}B | ${tot_ann:.1f}B/yr)",
            transform=ax.transAxes, fontsize=6.15, fontweight="bold", color="#0F172A", va="bottom", ha="left", parse_math=False,
        )

        top5 = c_agg.sort_values("Annual_B", ascending=False).head(5)
        lines = ["Top 5 (Mean/yr):"]
        for rk, (_, r) in enumerate(top5.iterrows(), 1):
            sh = r["Annual_B"] / tot_ann * 100
            nm_s = canon_country(r["Reporter_ISO3"]).replace("United States", "USA")
            lines.append(f"{rk}. {nm_s}: ${r['Annual_B']:.1f}B ({sh:.1f}%)")
        ax.text(
            0.014, 0.026, "\n".join(lines), transform=ax.transAxes, fontsize=4.85,
            color="#0F172A", va="bottom", ha="left", linespacing=1.16, parse_math=False,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#94A3B8", alpha=0.94, lw=0.55),
        )
        if era["tag"] == "A":
            ax.text(
                0.985, 0.026, "Grey: unreported pre-1992\n(former USSR / parts of Africa)",
                transform=ax.transAxes, fontsize=4.4, color="#475569", style="italic",
                va="bottom", ha="right", parse_math=False,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.82),
            )

    sm = mpl.cm.ScalarMappable(cmap="YlGnBu", norm=mpl.colors.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Mean Annual Export Turnover (Real 2015 USD bn/yr)", fontweight="semibold", fontsize=7.4)
    cbar.ax.tick_params(labelsize=6.8)

    save_one_earth_figure(fig, "Figure_2", is_main=True)


# =============================================================================
# FIGURE 3: FUNCTIONAL DECOUPLING, TOP 8+2 HUBS, PAGERANK & VIIT/HIIT
# =============================================================================
def build_figure_3():
    set_cell_style()
    df = pd.read_parquet(
        _panel_parquet(),
        columns=["Year", "Exporter_ISO3", "HS92_Code", "Processing_Form", "Value_Real_USD", "Quantity_t", "Has_Qty"],
    )
    df = df[~df["HS92_Code"].isin(NON_FOOD_HS92)].copy()
    interm_df = pd.read_csv(ONE_EARTH_DATA_DIR / "intermediation_hubs_2019_2023.csv")
    hiit = pd.read_csv(ONE_EARTH_DATA_DIR / "greenaway_hiit_viit_baci_annual_hs6.csv")

    df_2023 = df[df["Year"] == 2023].copy()

    key_eco = {
        "NOR": ("Norway", OKABE_ITO["blue"]),
        "POL": ("Poland", OKABE_ITO["reddish_purple"]),
        "CHL": ("Chile", OKABE_ITO["sky_blue"]),
        "ECU": ("Ecuador", OKABE_ITO["amber"]),
        "VNM": ("Vietnam", OKABE_ITO["bluish_green"]),
        "THA": ("Thailand", OKABE_ITO["orange"]),
        "IND": ("India", "#0F766E"),
        "NLD": ("Netherlands", OKABE_ITO["gray"]),
        "CHN": ("China", OKABE_ITO["vermillion"]),
        "RUS": ("Russia", OKABE_ITO["dark_slate"]),
    }
    rows_a = []
    for iso, (nm, col) in key_eco.items():
        sub = df_2023[(df_2023["Exporter_ISO3"] == iso) & (df_2023["Has_Qty"])]
        wt = sub["Quantity_t"].sum() / 1e6
        uv = sub["Value_Real_USD"].sum() / (sub["Quantity_t"].sum() * 1000.0)
        rows_a.append({"ISO3": iso, "Name": nm, "Weight_Mt": wt, "UV": uv, "Color": col})
    pan_a = pd.DataFrame(rows_a)

    top8_plus_hubs = ["NOR", "CHN", "ECU", "CHL", "VNM", "IND", "RUS", "CAN", "THA", "POL"]
    label_map_b = {iso: canon_country(iso) for iso in top8_plus_hubs}
    label_map_b["THA"] = "Thailand (Hub)"
    label_map_b["POL"] = "Poland (Hub)"

    pan_b = df_2023[df_2023["Exporter_ISO3"].isin(top8_plus_hubs)].groupby(["Exporter_ISO3", "Processing_Form"])["Value_Real_USD"].sum().unstack(fill_value=0) / 1e9
    pan_b = pan_b.loc[pan_b.sum(axis=1).sort_values(ascending=True).index]
    pan_b.index = [label_map_b[i] for i in pan_b.index]

    pan_c = interm_df[interm_df["Annual_Turnover_Real_USD_bn"] >= 0.40].copy()
    pan_c["PR_pct"] = pan_c["PageRank_alpha085"] * 100.0

    pan_d = hiit.sort_values("Total_TwoWay_Real_USD_M", ascending=False).head(10).sort_values("Total_TwoWay_Real_USD_M", ascending=True).copy()
    short_sp = {
        "Atlantic & Pacific Salmon": "Salmon",
        "Bluefin Tuna & Major Tunas": "Tunas",
        "Shrimp & Prawns": "Shrimp & Prawns",
        "Crabs, Lobsters & Other Crustaceans": "Crabs & Lobsters",
        "Other Marine & Freshwater Finfish": "Other Finfish",
        "Mussels, Oysters & Bivalves": "Bivalves",
        "Cod, Hake & Identified Whitefish (excl. HS92 uncoded pollock)": "Cod & Hake*",
        "Squid, Cuttlefish & Octopus": "Cephalopods",
        "Flatfish & Turbot": "Flatfish & Turbot",
        "Herring, Sardines & Small Pelagics": "Small Pelagics",
        "Sea Cucumber, Urchins & Invertebrates": "Invertebrates",
    }
    pan_d["Short"] = pan_d["Species_Group"].map(short_sp).fillna(pan_d["Species_Group"])

    fig = plt.figure(figsize=(WIDTH_IN, 5.55))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.0], left=0.085, right=0.985, top=0.945, bottom=0.575, wspace=0.35)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.96, 1.04], left=0.085, right=0.985, top=0.435, bottom=0.080, wspace=0.54)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    # Panel A
    add_panel_label(ax_a, "A", x=-0.20, y=1.04)
    for _, r in pan_a.iterrows():
        ax_a.scatter(r["Weight_Mt"], r["UV"], s=34, color=r["Color"], edgecolors="#1E293B", linewidth=0.55, zorder=4)
    ann_a = {
        "POL": ("Poland", (10, 2), "left"),
        "NOR": ("Norway", (9, 5), "left"),
        "ECU": ("Ecuador", (10, 6), "left"),
        "CHL": ("Chile", (-10, 6), "right"),
        "VNM": ("Vietnam", (10, 0), "left"),
        "THA": ("Thailand", (4, -13), "center"),
        "IND": ("India", (10, -9), "left"),
        "NLD": ("Netherlands", (-4, 13), "center"),
        "CHN": ("China\n(High-Vol. Secondary\nProcessor)", (-4, 22), "center"),
        "RUS": ("Russia", (9, 5), "left"),
    }
    for _, r in pan_a.iterrows():
        lbl_a, (dx, dy), ha = ann_a[r["ISO3"]]
        ax_a.annotate(
            lbl_a, xy=(r["Weight_Mt"], r["UV"]), xytext=(dx, dy),
            textcoords="offset points", ha=ha, va="center",
            fontsize=5.85 if r["ISO3"] == "CHN" else 6.3, fontweight="bold",
            color="#B91C1C" if r["ISO3"] == "CHN" else "#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5, shrinkB=2.5), zorder=5,
        )
    ax_a.set_xlabel("Net Traded Product Weight (Mt)", fontweight="semibold")
    ax_a.set_ylabel("Real Export Unit Value (2015 USD/kg)", fontweight="semibold")
    ax_a.set_xlim(0.0, 4.18)
    ax_a.set_ylim(1.55, 7.65)
    ax_a.text(0.12, 7.12, "High-Value Fresh & Processed (Poland, Norway)", fontsize=5.75, color="#B91C1C", style="italic")
    ax_a.text(0.12, 1.80, "Bulk Wild Landings (Russia)", fontsize=5.65, color="#0369A1", style="italic")

    # Panel B
    add_panel_label(ax_b, "B", x=-0.26, y=1.04)
    form_order = [
        "Fresh / Chilled", "Frozen", "Fillet & Meat",
        "Prepared / Preserved / Canned", "Smoked / Cured / Dried / Salted",
        "Live", "Roes, Livers & Flours",
    ]
    left = np.zeros(len(pan_b))
    for f_name in form_order:
        if f_name in pan_b.columns:
            vals = pan_b[f_name].values
            short_f = f_name.replace("Prepared / Preserved / Canned", "Prepared / Canned").replace("Smoked / Cured / Dried / Salted", "Smoked / Cured")
            ax_b.barh(pan_b.index, vals, left=left, label=short_f, color=PROCESSING_COLORS[f_name], height=0.66, edgecolor="#FFFFFF", linewidth=0.4)
            left += vals
    ax_b.tick_params(axis="y", labelsize=6.5)
    ax_b.set_xlabel("Real Export Value (2015 USD bn)", fontweight="semibold")
    ax_b.set_xlim(0, 14.5)
    ax_b.legend(
        loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=5.6, handlelength=1.2, borderpad=0.3, labelspacing=0.28,
    )

    # Panel C (UPGRADED P1-2: Two-Way Intermediation Ratio vs. Value-Added Export Share)
    add_panel_label(ax_c, "C", x=-0.22, y=1.08)
    ax_c.axvline(0.70, color="#94A3B8", linestyle=":", lw=0.8)
    ax_c.axhline(50.0, color="#94A3B8", linestyle=":", lw=0.8)
    ax_c.add_patch(patches.Rectangle((0.70, 50.0), 0.35, 58.0, fc="#FEF2F2", ec="none", alpha=0.55, zorder=0))
    ax_c.text(1.03, 106.0, "Core Processing\nHubs", fontsize=5.15, fontweight="bold", color="#B91C1C", va="top", ha="right", zorder=2)
    sc = ax_c.scatter(
        pan_c["Intermediation_Ratio"], pan_c["Export_VA_Share_Pct"],
        s=np.sqrt(pan_c["Annual_Turnover_Real_USD_bn"]) * 14.0 + 10.0,
        c=pan_c["PR_pct"], cmap="viridis", vmin=0.0, vmax=8.0,
        edgecolors="#1E293B", linewidth=0.45, alpha=0.88, zorder=3,
    )
    halo_c = [pe.withStroke(linewidth=2.0, foreground="#FFFFFF")]
    ann_c = {
        "POL": ("Poland", (-12, 2), "right"),
        "THA": ("Thailand", (6, 13), "left"),
        "DEU": ("Germany", (-12, 4), "right"),
        "CHN": ("China", (0, -14), "center"),
        "NLD": ("Netherlands", (-12, 13), "right"),
        "ESP": ("Spain", (-14, -10), "right"),
        "DNK": ("Denmark", (10, -10), "left"),
        "VNM": ("Vietnam", (-14, -10), "right"),
        "NOR": ("Norway", (11, -3), "left"),
        "RUS": ("Russia", (-12, -4), "right"),
        "ECU": ("Ecuador", (0, -14), "center"),
        "USA": ("USA", (10, 10), "left"),
        "JPN": ("Japan", (11, -11), "left"),
    }
    for _, r in pan_c[pan_c["ISO3"].isin(ann_c)].iterrows():
        lbl, (dx, dy), ha = ann_c[r["ISO3"]]
        ax_c.annotate(
            lbl, xy=(r["Intermediation_Ratio"], r["Export_VA_Share_Pct"]), xytext=(dx, dy),
            textcoords="offset points", ha=ha, va="center", fontsize=5.35, fontweight="bold",
            color="#0F172A", path_effects=halo_c,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.45, shrinkB=2.8), zorder=6,
        )
    ax_c.set_xlabel(r"Two-Way Intermediation $2\min(X,M)/(X+M)$", fontweight="semibold")
    ax_c.set_ylabel("Value-Added Export Share (%)", fontweight="semibold")
    ax_c.set_xlim(-0.04, 1.06)
    ax_c.set_ylim(-2, 108)
    div = make_axes_locatable(ax_c)
    cax = div.append_axes("right", size="4.8%", pad=0.05)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("PageRank (%)", fontsize=6.2, labelpad=2.0)
    cb.ax.tick_params(labelsize=5.8)

    # Panel D: Strict Annual HS6 BACI FOB HIIT vs VIIT, zero double-counting
    add_panel_label(ax_d, "D", x=-0.30, y=1.08)
    y_d = np.arange(len(pan_d))
    hiit_s = pan_d["HIIT_Share_15_Pct"].values
    viit_s = pan_d["VIIT_Share_15_Pct"].values
    viit25_s = pan_d["VIIT_Share_25_Pct"].values
    b_hiit = ax_d.barh(y_d, hiit_s, height=0.64, color=OKABE_ITO["sky_blue"], edgecolor="#FFFFFF", lw=0.4, label="HIIT (±15%)")
    b_viit = ax_d.barh(y_d, viit_s, left=hiit_s, height=0.64, color=OKABE_ITO["bluish_green"], edgecolor="#FFFFFF", lw=0.4, label="VIIT (±15%)")
    # Overlay ±25% stricter Fontagne-Freudenberg VIIT share marker (plotted from right: 100 - VIIT_25)
    s_25 = ax_d.scatter(100.0 - viit25_s, y_d, marker="D", s=16, color="#0F172A", zorder=5, label="±25% Cutoff")
    agg_hiit = float(hiit["HIIT_Real_USD_M"].sum() / hiit["Total_TwoWay_Real_USD_M"].sum() * 100.0)
    ax_d.axvline(agg_hiit, color="#334155", linestyle=":", linewidth=0.9)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(pan_d["Short"], fontsize=6.2)
    ax_d.set_xlim(0, 134)
    ax_d.set_xticks([0, 20, 40, 60, 80, 100])
    ax_d.set_xlabel("Annual HS6 Two-Way Trade (%)", fontweight="semibold")
    for idx, vt in enumerate(viit_s):
        ax_d.text(102.0, idx, f"VIIT {vt:.1f}%", va="center", ha="left", fontsize=5.65, fontweight="bold", color="#0F172A")
    ax_d.legend(
        handles=[b_hiit, b_viit, s_25],
        loc="lower center", bbox_to_anchor=(0.48, 1.018), ncol=3,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        fontsize=5.2, columnspacing=0.55, handlelength=0.95, borderpad=0.20,
    )

    save_one_earth_figure(fig, "Figure_3", is_main=True)


# =============================================================================
# FIGURE 4: US SECTION 301 TARIFFS + PROCESSING HETEROGENEITY + RI INSET
# =============================================================================
def build_figure_4():
    set_cell_style()
    df = pd.read_parquet(
        _panel_parquet(),
        columns=["Year", "Exporter_ISO3", "Importer_ISO3", "HS92_Code", "Species_Group", "Processing_Form", "Value_Real_USD"],
    )
    df = df[~df["HS92_Code"].isin(NON_FOOD_HS92)].copy()

    # Canonical Stage-1 econometrics outputs from 01b_one_earth_econometrics.py
    tdf = pd.read_csv(_in("summary/tariff/tariff_ppml_results.csv", "outputs/v2/tariff/tariff_ppml_results.csv"))
    form_df = pd.read_csv(ECON_DATA_DIR / "fig4d_tariff_7form_static_detrended.csv")
    ridf = pd.read_csv(ECON_DATA_DIR / "tariff_clean_ri_placebos.csv")
    ri_sum = pd.read_csv(ECON_DATA_DIR / "tariff_ri_comparison_summary.csv")
    hd_df = pd.read_csv(ECON_DATA_DIR / "tariff_honestdid_bounds.csv")
    econ = json.loads((ECON_DATA_DIR / "one_earth_econometrics_ledger.json").read_text(encoding="utf-8"))
    t101 = econ["task3_us_section301_tariffs"]["overall_full_101_codes"]
    tdiag = t101["detrended_T"]

    ri150_static = ri_sum[(ri_sum["RI_Pool"] == "Clean_ThirdCountry_Top150") & (ri_sum["Corridor"] == "CHN->USA_US_Tariffs") & (ri_sum["Estimator"] == "Static_DiD")].iloc[0]
    ri150_detr = ri_sum[(ri_sum["RI_Pool"] == "Clean_ThirdCountry_Top150") & (ri_sum["Corridor"] == "CHN->USA_US_Tariffs") & (ri_sum["Estimator"] == "Detrended_ES")].iloc[0]
    mbar_star = float(hd_df.loc[hd_df["Target_ID"] == "CHN_USA_PostMean_2019_2024", "Exact_Breakdown_Mbar_star"].iloc[0])

    asian = ["CHN", "VNM", "IDN", "IND", "THA"]
    us_imp = df[(df["Importer_ISO3"] == "USA") & (df["Exporter_ISO3"].isin(asian)) & df["Year"].between(2012, 2024)].copy()
    pan_a = us_imp.groupby(["Year", "Exporter_ISO3"])["Value_Real_USD"].sum().unstack() / 1e9

    es_t = tdf[(tdf["model"] == "Event study pair-year") & (tdf["Coefficient"].str.startswith("T_"))].copy()
    es_t["Year"] = es_t["Coefficient"].str.replace("T_", "").astype(int)
    es_t = pd.concat([es_t[["Year", "Estimate", "Std. Error"]], pd.DataFrame([{"Year": 2017, "Estimate": 0.0, "Std. Error": 0.0}])]).sort_values("Year")

    es_r = tdf[(tdf["model"] == "Event study pair-year") & (tdf["Coefficient"].str.startswith("R_"))].copy()
    es_r["Year"] = es_r["Coefficient"].str.replace("R_", "").astype(int)
    es_r = pd.concat([es_r[["Year", "Estimate", "Std. Error"]], pd.DataFrame([{"Year": 2017, "Estimate": 0.0, "Std. Error": 0.0}])]).sort_values("Year")

    us_sp = us_imp.copy()
    us_sp["Cat"] = np.where(
        us_sp["Processing_Form"] == "Fillet & Meat",
        "Finfish Fillets\n(All HS 0304)",
        np.where(
            us_sp["Species_Group"].isin(
                ["Shrimp & Prawns", "Bluefin Tuna & Major Tunas", "Crabs, Lobsters & Other Crustaceans", "Squid, Cuttlefish & Octopus"]
            ),
            us_sp["Species_Group"].replace({
                "Shrimp & Prawns": "Shrimp &\nPrawns",
                "Bluefin Tuna & Major Tunas": "Major\nTunas",
                "Crabs, Lobsters & Other Crustaceans": "Crabs &\nLobsters",
                "Squid, Cuttlefish & Octopus": "Cephalopods",
            }),
            None,
        ),
    )
    us_sp = us_sp[us_sp["Cat"].notna()].copy()
    us_sp["Period"] = np.where(us_sp["Year"].between(2015, 2017), "Pre", np.where(us_sp["Year"].between(2021, 2023), "Post", "Other"))
    us_sp = us_sp[us_sp["Period"] != "Other"].copy()
    us_sp["Group"] = np.where(us_sp["Exporter_ISO3"] == "CHN", "China", "SE / South Asia")
    pan_c = us_sp.groupby(["Cat", "Period", "Group"])["Value_Real_USD"].sum().unstack(fill_value=0) / 1e9

    # Panel D: ALL 7 processing forms (Full_101_Codes), static AND detrended side by side
    f_rows = form_df[(form_df["Scope"] == "Full_101_Codes") & (form_df["Processing_Form"] != "ALL PROCESSING FORMS COMBINED")].copy()
    f_rows = f_rows.sort_values("detrended_pct", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(WIDTH_IN, 5.65))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.115, right=0.980, top=0.945, bottom=0.085, wspace=0.38, hspace=0.35)
    axes = np.array([
        [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
    ])

    # Panel A
    ax = axes[0, 0]
    add_panel_label(ax, "A", x=-0.22, y=1.04)
    ax.axvspan(2023.5, 2024.5, color="#F1F5F9", zorder=0)
    styles = [
        ("CHN", "o", 1.6, OKABE_ITO["vermillion"], "China (Section 301 Target)"),
        ("IND", "s", 1.25, OKABE_ITO["bluish_green"], "India"),
        ("VNM", "^", 1.25, OKABE_ITO["blue"], "Vietnam"),
        ("IDN", "d", 1.25, OKABE_ITO["orange"], "Indonesia"),
        ("THA", "v", 1.25, OKABE_ITO["gray"], "Thailand"),
    ]
    for iso, mk, lw, col, lbl in styles:
        ax.plot(pan_a.index, pan_a[iso], marker=mk, lw=lw, ms=3.0, color=col, label=lbl)
    ax.axvline(2018, color="#DC2626", linestyle=":", linewidth=0.95)
    ax.text(
        2018.22, 3.28, "Section 301\nTariffs (2018)", fontsize=5.9, color="#B91C1C",
        fontweight="bold", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.88),
    )
    ax.set_xlabel("Year (2024* Prelim.)", fontweight="semibold")
    ax.set_ylabel("US Imports (2015 USD bn)", fontweight="semibold")
    ax.set_xlim(2011.7, 2024.45)
    ax.set_xticks([2012, 2014, 2016, 2018, 2020, 2022, 2024])
    ax.set_xticklabels(["2012", "2014", "2016", "2018", "2020", "2022", "2024*"])
    ax.set_ylim(0.10, 3.45)
    ax.legend(
        loc="lower left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=5.35, columnspacing=0.65, handlelength=1.4, borderpad=0.26,
    )

    # Panel B
    ax = axes[0, 1]
    add_panel_label(ax, "B", x=-0.22, y=1.04)
    ax.axvspan(2023.5, 2024.6, color="#F1F5F9", zorder=0)
    ax.axhline(0, color="#64748B", linestyle="--", lw=0.75)
    ax.axvline(2018, color="#DC2626", linestyle=":", lw=0.95)
    ax.errorbar(es_t["Year"] - 0.14, es_t["Estimate"], yerr=1.96 * es_t["Std. Error"], fmt="o", color=OKABE_ITO["vermillion"], ecolor=OKABE_ITO["vermillion"], elinewidth=0.95, capsize=1.8, ms=3.0, label=r"US Tariff (CHN $\rightarrow$ USA)")
    ax.errorbar(es_r["Year"] + 0.14, es_r["Estimate"], yerr=1.96 * es_r["Std. Error"], fmt="s", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["blue"], elinewidth=0.9, capsize=1.8, ms=2.7, alpha=0.85, label=r"Retaliation (USA $\rightarrow$ CHN)")
    yrs_tr = np.array([2010, 2024])
    slope = float(tdiag["pretrend_slope_per_year"])
    ax.plot(yrs_tr, slope * (yrs_tr - 2017), color="#94A3B8", linestyle="-.", lw=0.95, label=f"CHN→USA pre-trend ({slope:.3f}/yr)")
    ax.text(
        2009.65, 0.72,
        f"CHN→USA pre-trend:\nWald p = {tdiag['pre_wald_p']:.4f} (decline pre-2018)",
        fontsize=5.35, color="#475569", va="top", ha="left", fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.86),
    )
    mbar_disp = f"{mbar_star + 1e-9:.3f}"
    ax.text(
        2024.45, -1.52,
        "CHN→USA detrended:\n"
        + rf"$\beta = {tdiag['post_mean_beta_trend_adjusted']:.3f}$ (SE {tdiag['post_mean_trend_adjusted_se']:.3f})" + "\n"
        + rf"Breakdown $\overline{{M}}^* = {mbar_disp}$ (< 1)",
        fontsize=5.30, color="#B91C1C", fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#FECACA", lw=0.55, alpha=0.93),
    )
    ax.set_xlabel("Year (2024* Prelim.)", fontweight="semibold")
    ax.set_ylabel(r"PPML Event-Study $\beta_k$ (vs. 2017)", fontweight="semibold")
    ax.set_xlim(2009.3, 2024.7)
    ax.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
    ax.set_xticklabels(["2010", "2012", "2014", "2016", "2018", "2020", "2022", "2024*"])
    ax.set_ylim(-1.60, 0.78)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.15, borderpad=0.24, handlelength=1.25)

    # Panel C
    ax = axes[1, 0]
    add_panel_label(ax, "C", x=-0.22, y=1.04)
    pre_s = pan_c.loc[(slice(None), "Pre"), :].reset_index()
    post_s = pan_c.loc[(slice(None), "Post"), :].reset_index()
    comp = pd.merge(pre_s[["Cat", "China", "SE / South Asia"]], post_s[["Cat", "China", "SE / South Asia"]], on="Cat", suffixes=("_Pre", "_Post"))
    comp["Delta_CHN"] = comp["China_Post"] - comp["China_Pre"]
    comp["Delta_Asia"] = comp["SE / South Asia_Post"] - comp["SE / South Asia_Pre"]
    comp = comp.sort_values("Delta_CHN", ascending=True).reset_index(drop=True)
    yc = np.arange(len(comp))
    bh = 0.34
    ax.barh(yc + bh / 2, comp["Delta_CHN"], height=bh, color=OKABE_ITO["vermillion"], label="China Change", edgecolor="#FFFFFF", lw=0.4)
    ax.barh(yc - bh / 2, comp["Delta_Asia"], height=bh, color=OKABE_ITO["blue"], label="South & SE Asia Change", edgecolor="#FFFFFF", lw=0.4)
    ax.axvline(0, color="#334155", lw=0.75)
    ax.set_yticks(yc)
    ax.set_yticklabels(comp["Cat"], fontsize=6.5)
    ax.set_xlabel("Net Import Change: 2021–23 vs. 2015–17\n(2015 USD bn)", fontweight="semibold")
    ax.set_xlim(-1.35, 1.38)
    ax.set_xticks([-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2])
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.7, borderpad=0.3)

    # Panel D: ALL 7 Processing Forms (Static vs Detrended, Detrended Primary) + Clean 150-Pair RI Inset
    ax = axes[1, 1]
    add_panel_label(ax, "D", x=-0.29, y=1.04)
    ax.axvline(0, color="#334155", linestyle="--", lw=0.8)
    yf = np.arange(len(f_rows))
    dy = 0.17
    x_cap = 112.0
    for i, r in f_rows.iterrows():
        # Static DiD (top offset, muted slate circle)
        ax.plot([r["static_pct_ci95_lo"], r["static_pct_ci95_hi"]], [i + dy, i + dy], color="#94A3B8", lw=1.05, zorder=2)
        s_sig = float(r["static_p"]) < 0.05
        ax.plot(r["static_pct"], i + dy, marker="o", ms=3.3, color="#64748B", markerfacecolor="#64748B" if s_sig else "#FFFFFF", markeredgewidth=0.85, zorder=3)

        # Detrended (bottom offset, primary bold square)
        d_sig = float(r["detrended_p"]) < 0.05
        d_col = OKABE_ITO["vermillion"] if d_sig else OKABE_ITO["blue"]
        d_lo = float(r["detrended_pct_ci95_lo"])
        d_hi = float(r["detrended_pct_ci95_hi"])
        clipped_hi = d_hi > x_cap
        ax.plot([d_lo, min(d_hi, x_cap)], [i - dy, i - dy], color=d_col, lw=1.45, zorder=4)
        if clipped_hi:
            ax.annotate("", xy=(x_cap + 4.0, i - dy), xytext=(x_cap - 4.0, i - dy), arrowprops=dict(arrowstyle="->", color=d_col, lw=1.2), zorder=4)
        ax.plot(r["detrended_pct"], i - dy, marker="s", ms=4.1, color=d_col, markerfacecolor=d_col if d_sig else "#FFFFFF", markeredgewidth=1.0, zorder=5)

        lbl_d = f"{r['detrended_pct']:+.1f}%" + ("*" if d_sig else " (ns)")
        # Position numeric detrended labels in guaranteed open space (never overlapping bars or lower-right RI inset)
        form_nm = str(r["Processing_Form"])
        if form_nm == "Prepared / Preserved / Canned":
            ax.text(float(r["static_pct_ci95_hi"]) + 3.0, i, lbl_d, va="center", ha="left", fontsize=5.2, fontweight="bold", color=d_col)
        elif form_nm == "Live":
            ax.text(d_hi + 3.0, i, lbl_d, va="center", ha="left", fontsize=5.2, fontweight="bold", color=d_col)
        elif form_nm == "Roes, Livers & Flours":
            ax.text(float(r["static_pct_ci95_hi"]) + 3.0, i + 0.19, lbl_d, va="center", ha="left", fontsize=5.1, color="#475569")
        elif form_nm == "Frozen":
            ax.text(d_hi + 3.0, i, lbl_d, va="center", ha="left", fontsize=5.2, fontweight="bold", color=d_col)
        elif form_nm == "Fillet & Meat":
            ax.text(d_hi + 3.0, i, lbl_d, va="center", ha="left", fontsize=5.1, color="#475569")
        elif form_nm == "Fresh / Chilled":
            ax.text(d_hi + 3.0, i, lbl_d, va="center", ha="left", fontsize=5.1, color="#475569")
        else:  # Smoked / Cured / Dried / Salted
            ax.text(float(r["static_pct_ci95_hi"]) + 4.0, i + 0.19, lbl_d, va="center", ha="left", fontsize=5.1, color="#475569")

    short_forms = [
        f.replace("Prepared / Preserved / Canned", "Prepared/Canned")
         .replace("Smoked / Cured / Dried / Salted", "Smoked/Cured")
         .replace("Roes, Livers & Flours", "Roes & Flours")
        for f in f_rows["Processing_Form"]
    ]
    ax.set_yticks(yf)
    ax.set_yticklabels(short_forms, fontsize=6.15)
    ax.set_xlim(-102, 134)
    ax.set_xticks([-100, -75, -50, -25, 0, 25, 50, 75, 100])
    ax.set_ylim(-0.65, len(f_rows) - 0.25)
    ax.set_xlabel("Post-Tariff Trade Effect (%, Static vs. Detrended)", fontweight="semibold")
    h_d = [
        Line2D([0], [0], marker="o", color="#64748B", lw=1.0, ms=3.3, label="Static DiD"),
        Line2D([0], [0], marker="s", color=OKABE_ITO["vermillion"], lw=1.35, ms=3.8, label="Detrended (p<0.05)"),
        Line2D([0], [0], marker="s", color=OKABE_ITO["blue"], mfc="#FFFFFF", lw=1.35, ms=3.8, label="Detrended (ns)"),
    ]
    ax.legend(
        handles=h_d, loc="lower center", bbox_to_anchor=(0.48, 1.012), ncol=3,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
        fontsize=4.75, borderpad=0.20, handlelength=1.05, columnspacing=0.55,
    )

    # Clean SUTVA-Free 150-Pair Third-Country RI inset in open lower-right pocket (zero overlap!)
    clean_ri = ridf[ridf["Rank"] <= 150]["beta_static"].dropna()
    ax_in = ax.inset_axes([0.640, 0.085, 0.345, 0.385])
    ri_plot = clean_ri[(clean_ri >= -2.4) & (clean_ri <= 2.4)]
    ax_in.hist(ri_plot, bins=15, color="#CBD5E1", edgecolor="#475569", lw=0.38)
    ax_in.axvline(float(ri150_static["Observed_Beta"]), color=OKABE_ITO["vermillion"], lw=1.15)
    ax_in.set_xlim(-2.5, 2.5)
    ax_in.set_ylim(0, ax_in.get_ylim()[1] * 1.24)
    ax_in.text(
        2.38, ax_in.get_ylim()[1] * 0.94,
        f"p={float(ri150_static['p_two_sided']):.3f}\n(detr:\n{float(ri150_detr['p_two_sided']):.3f})",
        fontsize=4.3, fontweight="bold", color=OKABE_ITO["vermillion"], va="top", ha="right",
    )
    ax_in.set_title("Clean 150-Pair RI", fontsize=5.0, fontweight="bold", pad=1.3)
    ax_in.set_xlabel(r"Placebo $\beta$", fontsize=4.5, labelpad=0.2)
    ax_in.tick_params(labelsize=4.2, pad=0.7, length=1.3)
    ax_in.grid(False)

    save_one_earth_figure(fig, "Figure_4", is_main=True)


# =============================================================================
# FIGURE 5: RUSSIAN SANCTIONS, EAST ASIAN PIVOT, PPML ES & CHINA PROCESSING
# =============================================================================
def build_figure_5():
    set_cell_style()
    uv = pd.read_csv(_in("summary/sanctions/russia_unit_values_nominal_usd_per_kg.csv", "outputs/v2/sanctions/russia_unit_values_nominal_usd_per_kg.csv"))

    # Canonical Stage-1 econometrics outputs from 01b_one_earth_econometrics.py
    mir_vs_baci = pd.read_csv(ECON_DATA_DIR / "sanctions_mirror_vs_baci_destinations_2015_2024.csv")
    es_all = pd.read_csv(ECON_DATA_DIR / "fig5d_sanctions_event_study_specs.csv")
    ts5 = pd.read_csv(ECON_DATA_DIR / "table_s5_sanctions_models_summary.csv").set_index("Spec_ID")
    intra_df = pd.read_csv(ECON_DATA_DIR / "sanctions_intranational_3way_fe.csv")
    f5e = pd.read_csv(ECON_DATA_DIR / "fig5e_whitefish_channel_tonnage_value_2018_2024.csv")

    ap = pd.read_parquet(
        _panel_parquet(),
        columns=["Year", "Exporter_ISO3", "Importer_ISO3", "HS92_Code", "Species_Group", "Value_USD"],
    )
    ap = ap[~ap["HS92_Code"].isin(NON_FOOD_HS92)].copy()
    rus_ea = ap[(ap["Exporter_ISO3"] == "RUS") & (ap["Importer_ISO3"].isin(["CHN", "KOR", "JPN"])) & (ap["Year"] >= 2015)].copy()
    hs6 = rus_ea["HS92_Code"].astype(str).str.zfill(6)
    rus_ea["Sp_Cat"] = np.where(
        (rus_ea["Species_Group"] == "Cod, Hake, Pollock & Whitefish") | hs6.isin(["030379", "030410", "030420", "030490"]),
        "Cod, Pollock & Whitefish",
        np.where(
            rus_ea["Species_Group"] == "Crabs, Lobsters & Other Crustaceans",
            "Crabs & Crustaceans",
            np.where(
                hs6 == "030380",
                "Pollock & Salmon Roes",
                np.where(rus_ea["Species_Group"] == "Atlantic & Pacific Salmon", "Salmon", "Herring & Other"),
            ),
        ),
    )
    pan_b = rus_ea.groupby(["Year", "Sp_Cat"])["Value_USD"].sum().unstack(fill_value=0) / 1e9

    es_baci20 = es_all[es_all["Spec_ID"] == "BACI_All_101_base2020"].sort_values("Year")
    es_wf20 = es_all[es_all["Spec_ID"] == "BACI_Identified_Whitefish_base2020"].sort_values("Year")
    es_crab20 = es_all[(es_all["Spec_ID"] == "BACI_Crabs_Crustaceans_base2020") & (es_all["Year"] <= 2022)].sort_values("Year")

    # Panel E series (Combined HS 030363/67 raw; Combined HS 030471/75 fillets; 2018-2024)
    f5e_c = f5e[f5e["Commodity_Scope"].str.contains("Combined", na=False)].copy()
    e_rus = f5e_c[f5e_c["Series_ID"] == "CHN_imp_RUS_raw"].sort_values("Year").reset_index(drop=True)
    e_cf = f5e_c[f5e_c["Series_ID"] == "CHN_imp_US_NOR_raw"].sort_values("Year").reset_index(drop=True)
    e_usa_chn = f5e_c[f5e_c["Series_ID"] == "USA_imp_CHN_fillets"].sort_values("Year").reset_index(drop=True)
    e_usa_oth = f5e_c[f5e_c["Series_ID"] == "USA_imp_NonCHN_NonRUS_fillets"].sort_values("Year").reset_index(drop=True)

    fig = plt.figure(figsize=(WIDTH_IN, 5.65))
    gs_top = gridspec.GridSpec(1, 3, figure=fig, left=0.075, right=0.985, top=0.940, bottom=0.585, wspace=0.33)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.455, bottom=0.080, wspace=0.26)

    ax1 = fig.add_subplot(gs_top[0, 0])
    ax2 = fig.add_subplot(gs_top[0, 1])
    ax3 = fig.add_subplot(gs_top[0, 2])
    ax4 = fig.add_subplot(gs_bot[0, 0])

    # Panel E: 2-tier stacked physical tonnage sub-panels sharing 2018-2024* x-axis
    gs_e = gs_bot[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
    ax5_top = fig.add_subplot(gs_e[0, 0])
    ax5_bot = fig.add_subplot(gs_e[1, 0], sharex=ax5_top)

    # Panel A: BACI vs Consistent Partner-Mirror (2022 Reporting Break Visible)
    add_panel_label(ax1, "A", x=-0.26, y=1.05)
    ax1.axvspan(2023.5, 2024.5, color="#F1F5F9", zorder=0)
    ax1.plot(mir_vs_baci["Year"], mir_vs_baci["BACI_East_Asia_CHN_KOR_JPN_bn"], color=OKABE_ITO["orange"], lw=1.50, marker="o", ms=2.4, label="East Asia (BACI)")
    ax1.plot(mir_vs_baci["Year"], mir_vs_baci["MirrorImp_East_Asia_CHN_KOR_JPN_bn"], color="#92400E", lw=1.15, ls="--", marker="d", ms=2.0, label="East Asia (Partner-Mirror)")
    ax1.plot(mir_vs_baci["Year"], mir_vs_baci["BACI_EU27_bn"], color=OKABE_ITO["blue"], lw=1.25, marker="s", ms=2.2, label="EU-27 (Non-Embargoed)")
    ax1.plot(mir_vs_baci["Year"], mir_vs_baci["BACI_Sanctioning_USA_GBR_CAN_bn"], color=OKABE_ITO["vermillion"], lw=1.45, marker="^", ms=2.4, label="Sanctioning (USA/GBR/CAN)")
    ax1.plot(mir_vs_baci["Year"], mir_vs_baci["BACI_Other_bn"], color=OKABE_ITO["gray"], lw=0.95, linestyle=":", label="Other Destinations")
    ax1.axvline(2022, color="#DC2626", linestyle=":", lw=0.95)

    mb_idx = mir_vs_baci.set_index("Year")
    claims_ledger = json.loads((ONE_EARTH_DATA_DIR / "one_earth_claims_ledger.json").read_text(encoding="utf-8"))
    s_drop_pct = float(claims_ledger["legacy_v2_baseline_reference"]["russia_exports"]["sanctioning_collapse_pct"])
    ea_baci_2122 = (mb_idx.loc[2022, "BACI_East_Asia_CHN_KOR_JPN_bn"] / mb_idx.loc[2021, "BACI_East_Asia_CHN_KOR_JPN_bn"] - 1.0) * 100.0
    ea_mir_2122 = (mb_idx.loc[2022, "MirrorImp_East_Asia_CHN_KOR_JPN_bn"] / mb_idx.loc[2021, "MirrorImp_East_Asia_CHN_KOR_JPN_bn"] - 1.0) * 100.0
    ax1.text(2021.75, 2.22, f"2022 Sanctions\n({s_drop_pct:.1f}% direct)", fontsize=5.15, color="#B91C1C", fontweight="bold", ha="right", va="center")
    ax1.annotate(
        f"Reporting break\n(+{ea_baci_2122:.0f}% vs +{ea_mir_2122:.0f}%)",
        xy=(2021.0, mb_idx.loc[2021, "BACI_East_Asia_CHN_KOR_JPN_bn"]), xytext=(2018.1, 4.45),
        fontsize=4.75, color="#92400E", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=0.6, shrinkB=2.0),
    )
    ax1.set_xlim(2014.7, 2024.45)
    ax1.set_xticks([2016, 2018, 2020, 2022, 2024])
    ax1.set_xticklabels(["2016", "2018", "2020", "2022", "2024*"])
    ax1.set_ylim(0, 6.95)
    ax1.set_xlabel("Year (2024* Prelim.)", fontweight="semibold")
    ax1.set_ylabel("Russian Exports (USD bn)", fontweight="semibold")
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.65, borderpad=0.20, handlelength=1.30, labelspacing=0.18)

    # Panel B
    add_panel_label(ax2, "B", x=-0.26, y=1.05)
    ax2.axvspan(2023.5, 2024.45, color="#F1F5F9", zorder=0)
    sp_cols = [
        ("Cod, Pollock & Whitefish", "Cod & Whitefish", OKABE_ITO["blue"]),
        ("Crabs & Crustaceans", "Crabs & Crustaceans", OKABE_ITO["reddish_purple"]),
        ("Pollock & Salmon Roes", "Pollock & Salmon Roes", OKABE_ITO["sky_blue"]),
        ("Salmon", "Salmon", OKABE_ITO["bluish_green"]),
        ("Herring & Other", "Herring & Other", OKABE_ITO["gray"]),
    ]
    ys = [pan_b[c[0]].values if c[0] in pan_b.columns else np.zeros(len(pan_b)) for c in sp_cols]
    ax2.stackplot(pan_b.index, *ys, labels=[c[1] for c in sp_cols], colors=[c[2] for c in sp_cols], alpha=0.88)
    ax2.axvline(2022, color="#DC2626", linestyle=":", lw=0.95)
    ax2.set_xlim(2015, 2024.15)
    ax2.set_xticks([2016, 2018, 2020, 2022, 2024])
    ax2.set_xticklabels(["2016", "2018", "2020", "2022", "2024*"])
    ax2.set_ylim(0, 6.95)
    ax2.set_xlabel("Year (2024* Prelim.)", fontweight="semibold")
    ax2.set_ylabel("Exports to East Asia (USD bn)", fontweight="semibold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.95, borderpad=0.22, handlelength=1.15)

    # Panel C
    add_panel_label(ax3, "C", x=-0.26, y=1.05)
    ax3.axvspan(2023.5, 2024.5, color="#F1F5F9", zorder=0)
    ax3.plot(uv["Year"], uv["Sanctioning (USA,GBR,CAN)"], color=OKABE_ITO["vermillion"], lw=1.5, marker="^", ms=2.5, label="Sanctioning (USA/GBR/CAN)")
    ax3.plot(uv["Year"], uv["EU27"], color=OKABE_ITO["blue"], lw=1.3, marker="s", ms=2.3, label="EU-27")
    ax3.plot(uv["Year"], uv["CHN/KOR/JPN"], color=OKABE_ITO["orange"], lw=1.45, marker="o", ms=2.5, label="East Asia (CHN/KOR/JPN)")
    ax3.axvline(2022, color="#DC2626", linestyle=":", lw=0.95)
    uv_2023 = float(uv.loc[uv["Year"] == 2023, "Sanctioning (USA,GBR,CAN)"].iloc[0])
    ax3.annotate(
        "Crab corridor\ncollapse", xy=(2023, uv_2023), xytext=(2018.4, 11.2),
        fontsize=5.6, color=OKABE_ITO["vermillion"], fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermillion"], lw=0.7, shrinkB=2.5),
    )
    ax3.set_xlim(2014.7, 2024.45)
    ax3.set_xticks([2016, 2018, 2020, 2022, 2024])
    ax3.set_xticklabels(["2016", "2018", "2020", "2022", "2024*"])
    ax3.set_ylim(0, 29.5)
    ax3.set_xlabel("Year (2024* Prelim.)", fontweight="semibold")
    ax3.set_ylabel("Export Unit Value (USD/kg)", fontweight="semibold")
    ax3.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.95, borderpad=0.22, handlelength=1.35)

    # Panel D: Base-2020 Event Study + Crab vs. Identified-Whitefish Structural Split
    add_panel_label(ax4, "D", x=-0.16, y=1.04)
    ax4.axvspan(2023.5, 2024.7, color="#F1F5F9", zorder=0)
    ax4.axhline(0, color="#64748B", linestyle="--", lw=0.75)
    ax4.axvline(2022, color="#DC2626", linestyle=":", lw=0.95)
    ax4.errorbar(
        es_baci20["Year"] - 0.18, es_baci20["Estimate"], yerr=1.96 * es_baci20["SE"], fmt="o",
        color=OKABE_ITO["vermillion"], ecolor=OKABE_ITO["vermillion"],
        elinewidth=1.0, capsize=1.6, ms=2.8, label="All Seafood (BACI, base 2020)",
    )
    ax4.errorbar(
        es_wf20["Year"] + 0.18, es_wf20["Estimate"], yerr=1.96 * es_wf20["SE"], fmt="s",
        color=OKABE_ITO["blue"], ecolor=OKABE_ITO["blue"],
        elinewidth=0.9, capsize=1.6, ms=2.5, alpha=0.90, label="Identified Whitefish (base 2020)",
    )
    ax4.errorbar(
        es_crab20["Year"], es_crab20["Estimate"], yerr=1.96 * es_crab20["SE"], fmt="^",
        color=OKABE_ITO["bluish_green"], ecolor=OKABE_ITO["bluish_green"],
        elinewidth=0.85, capsize=1.5, ms=2.6, alpha=0.92, label="Crabs & Crustaceans (base 2020)",
    )
    # Off-scale crab complete-ban collapse indicator (2023: -8.50, 2024: -19.40)
    ax4.annotate(
        "Crabs 2023–24:\n−8.5 / −19.4\n(full ban)",
        xy=(2022.42, -7.22), xytext=(2020.45, -3.55),
        fontsize=4.65, fontweight="bold", color=OKABE_ITO["bluish_green"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=OKABE_ITO["bluish_green"], lw=0.55, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["bluish_green"], lw=0.75, shrinkB=1.5),
        zorder=6,
    )

    intra_row = intra_df[(intra_df["Unit_Mode"] == "LWE_qty") & (intra_df["Specification"] == "2012-2023_LLY_CtrlImp")].iloc[0]
    mir_ea = ts5.loc["MirrorImp_All_2015_2024_base2020"]
    crab_ea = ts5.loc["BACI_Crabs_Crustaceans_base2020"]
    wf_ea = ts5.loc["BACI_Identified_Whitefish_base2020"]
    fin_ea = ts5.loc["BACI_All_Finfish_base2020"]
    ax4.text(
        2011.55, -7.28,
        f"Consistent Mirror EA redir.: {mir_ea['Rel_EA_All']:+.2f} ($p={mir_ea['Rel_EA_All_p']:.3f}$)\n"
        f"3-Way Intranat. Div. (LWE): $\\hat{{D}}={intra_row['D_nonS_post']:+.2f}$ ($p={intra_row['D_nonS_post_p']:.2f}$, NS)\n"
        f"EA Split (base 2020): Crabs {crab_ea['Rel_EA_All']:+.2f} ($p={crab_ea['Rel_EA_All_p']:.3f}$)\n"
        f"Ident. Whitefish {wf_ea['Rel_EA_All']:+.2f} ($p<0.001$) | Finfish {fin_ea['Rel_EA_All']:+.2f} (NS)",
        fontsize=4.40, color="#1E293B", va="bottom", ha="left", linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.55, alpha=0.96),
        zorder=5,
    )
    ax4.set_xlim(2011.2, 2024.75)
    ax4.set_xticks([2012, 2014, 2016, 2018, 2020, 2022, 2024])
    ax4.set_xticklabels(["2012", "2014", "2016", "2018", "2020", "2022", "2024*"])
    ax4.set_ylim(-7.60, 2.55)
    ax4.set_xlabel("Year (2024* Prelim.)", fontweight="semibold")
    ax4.set_ylabel(r"PPML Sanctions Elasticity $s_k$ (Base 2020)", fontweight="semibold")
    ax4.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.75, borderpad=0.20, labelspacing=0.18)

    # Panel E: 2-Tier Physical Tonnage (kt) with CHN<-USA+NOR Counterfactual & USA<-Non-CHN/Non-RUS Benchmark
    add_panel_label(ax5_top, "E", x=-0.16, y=1.08)
    yrs_e = e_rus["Year"].astype(int).values
    x5 = np.arange(len(yrs_e))
    bw = 0.36
    # x5 indices: 0=2018, 1=2019, 2=2020, 3=2021, 4=2022, 5=2023, 6=2024*

    # Top sub-panel: China raw frozen cod & pollock imports (HS 030363/67)
    ax5_top.axvspan(5.5, 6.55, color="#F1F5F9", zorder=0)
    ax5_top.bar(x5 - bw / 2, e_rus["Weight_kt"], width=bw, color=OKABE_ITO["blue"], edgecolor="#FFFFFF", lw=0.4, label="CHN←RUS Raw Cod/Pollock")
    ax5_top.bar(x5 + bw / 2, e_cf["Weight_kt"], width=bw, color=OKABE_ITO["orange"], edgecolor="#FFFFFF", lw=0.4, label="CHN←USA+NOR Counterfactual")
    for i in range(len(yrs_e)):
        ax5_top.text(i - bw / 2, e_rus["Weight_kt"].iloc[i] + 18, f"{e_rus['Weight_kt'].iloc[i]:.0f}", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=OKABE_ITO["blue"])
        ax5_top.text(i + bw / 2, e_cf["Weight_kt"].iloc[i] + 18, f"{e_cf['Weight_kt'].iloc[i]:.0f}", ha="center", va="bottom", fontsize=4.55, fontweight="semibold", color="#9A3412")
    ax5_top.axvline(3.5, color="#DC2626", linestyle=":", lw=0.9)
    ax5_top.axvline(5.45, color="#334155", linestyle="--", lw=0.85)
    ax5_top.text(3.42, 965, "EO 14068\n(Mar 2022)", fontsize=4.55, color="#B91C1C", fontweight="bold", va="top", ha="right")
    ax5_top.text(5.38, 965, "EO 14114\n(Dec 2023)", fontsize=4.55, color="#334155", fontweight="bold", va="top", ha="right")
    ax5_top.set_ylim(0, 1020)
    ax5_top.set_yticks([0, 300, 600, 900])
    ax5_top.set_ylabel("CHN Raw (kt)", fontsize=6.4, fontweight="semibold")
    ax5_top.tick_params(axis="x", labelbottom=False)
    ax5_top.tick_params(axis="y", labelsize=6.0)
    ax5_top.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.45, borderpad=0.18, labelspacing=0.15, handlelength=1.1)

    # Bottom sub-panel: US frozen cod & pollock fillet imports (HS 030471/75)
    ax5_bot.axvspan(5.5, 6.55, color="#F1F5F9", zorder=0)
    ax5_bot.bar(x5 - bw / 2, e_usa_chn["Weight_kt"], width=bw, color=OKABE_ITO["bluish_green"], edgecolor="#FFFFFF", lw=0.4, label="USA←CHN Fillets")
    ax5_bot.bar(x5 + bw / 2, e_usa_oth["Weight_kt"], width=bw, color=OKABE_ITO["reddish_purple"], edgecolor="#FFFFFF", lw=0.4, label="USA←Non-CHN/Non-RUS Benchmark")
    for i in range(len(yrs_e)):
        ax5_bot.text(i - bw / 2, e_usa_chn["Weight_kt"].iloc[i] + 2.2, f"{e_usa_chn['Weight_kt'].iloc[i]:.0f}", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=OKABE_ITO["bluish_green"])
        ax5_bot.text(i + bw / 2, e_usa_oth["Weight_kt"].iloc[i] + 2.2, f"{e_usa_oth['Weight_kt'].iloc[i]:.0f}", ha="center", va="bottom", fontsize=4.55, fontweight="semibold", color="#7E22CE")
    ax5_bot.axvline(3.5, color="#DC2626", linestyle=":", lw=0.9)
    ax5_bot.axvline(5.45, color="#334155", linestyle="--", lw=0.85)
    # Highlight 2022->2023 pre-EO 14114 contraction (-24.0%)
    ax5_bot.annotate(
        "−24% in 2023\n(pre-EO 14114)",
        xy=(4.82, 60.5), xytext=(5.48, 93.0),
        fontsize=4.55, fontweight="bold", color="#B91C1C", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="#FECACA", lw=0.45, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.65, shrinkB=1.5),
        zorder=6,
    )
    ax5_bot.set_xlim(-0.55, 6.55)
    ax5_bot.set_xticks(x5)
    ax5_bot.set_xticklabels([f"{y}*" if y == 2024 else str(y) for y in yrs_e], fontsize=6.4)
    ax5_bot.set_ylim(0, 114)
    ax5_bot.set_yticks([0, 30, 60, 90])
    ax5_bot.set_ylabel("US Fillets (kt)", fontsize=6.4, fontweight="semibold")
    ax5_bot.set_xlabel("Year (UN Comtrade HS17/22; 2024* Prelim.)", fontweight="semibold")
    ax5_bot.tick_params(axis="y", labelsize=6.0)
    ax5_bot.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.45, borderpad=0.18, labelspacing=0.15, handlelength=1.1)

    save_one_earth_figure(fig, "Figure_5", is_main=True)


# =============================================================================
# FIGURE 6: GLOBAL VULNERABILITY + SIDS/AFRICA SUBMAPS + POPULATION AT RISK
# =============================================================================
def _project_box_outline(lon0, lon1, lat0, lat1, transformer, n=60):
    xs = np.concatenate([np.linspace(lon0, lon1, n), np.full(n, lon1), np.linspace(lon1, lon0, n), np.full(n, lon0)])
    ys = np.concatenate([np.full(n, lat0), np.linspace(lat0, lat1, n), np.full(n, lat1), np.linspace(lat1, lat0, n)])
    return transformer.transform(xs, ys)


def _overlay_microstates_50m(ax, exp_df, cmap, norm, tiny_isos, lon_bounds, lat_bounds, transformer=None, shift_pacific=False, size=24, val_col="Exposure_net"):
    targets = exp_df[exp_df["ISO3"].isin(tiny_isos)]
    for _, r in targets.iterrows():
        iso = r["ISO3"]
        if iso not in MICROSTATE_COORDS:
            continue
        lon, lat = MICROSTATE_COORDS[iso]
        if shift_pacific and lon < 0:
            lon = lon + 360.0
        if lon_bounds[0] <= lon <= lon_bounds[1] and lat_bounds[0] <= lat <= lat_bounds[1]:
            px, py = transformer.transform(lon, lat) if transformer is not None else (lon, lat)
            ax.scatter(px, py, s=size, color=cmap(norm(r[val_col])), edgecolors="#0F172A", linewidth=0.55, zorder=6)


def _fmt_pop_m(pop_m: float) -> str:
    if pd.isna(pop_m):
        return ""
    if pop_m >= 10.0:
        return f"{pop_m:.1f}M"
    return f"{pop_m:.2f}M"


def build_figure_6():
    set_cell_style()
    ledger_path = ONE_EARTH_DATA_DIR / "one_earth_claims_ledger.json"
    pop_csv_path = ONE_EARTH_DATA_DIR / "population_exposure_summary.csv"
    with open(ledger_path, encoding="utf-8") as f:
        ledger = json.load(f)
    exp_df = pd.read_csv(pop_csv_path)
    exp_df["ISO3"] = exp_df["ISO3"].astype(str).str.upper()

    cohorts = ledger["population_and_protein_at_risk"]["cohorts"]
    cv = ledger["population_and_protein_at_risk"]["construct_validity_net_exposure"]
    top30_lmic_pop = float(cohorts["primary_top30_net_lmics_sids"]["population_millions"])
    top30_lmic_n = int(cohorts["primary_top30_net_lmics_sids"]["n_economies"])
    top15_lmic_pop = float(cohorts["primary_top15_net_lmics_sids"]["population_millions"])
    top15_lmic_n = int(cohorts["primary_top15_net_lmics_sids"]["n_economies"])

    world50 = gpd.read_file(_geo_50m())
    iso_col = "ADM0_A3" if "ADM0_A3" in world50.columns else "ISO_A3"
    world50["ISO3"] = world50[iso_col].astype(str).str.upper()
    world50 = world50[world50["ISO3"] != "ATA"].copy()
    world_w = world50.merge(exp_df[["ISO3", "Exposure_net", "Rank_net"]], on="ISO3", how="left")

    # Small islands / city-states ONLY (never Libya or continental states!)
    tiny_isos_global = {
        "SYC", "FJI", "WSM", "BHS", "MAC", "HKG", "VUT", "KNA", "MDV", "MUS",
        "COM", "CPV", "STP", "KIR", "FSM", "MHL", "TON", "TUV", "PYF", "ATG",
        "BRB", "GRD", "LCA", "VCT", "BHR", "MLT", "SGP", "SLB", "SWZ", "NCL",
    }
    tiny_isos_zoom = tiny_isos_global - {"SWZ"}

    cmap = plt.get_cmap("YlOrRd")
    norm = mpl.colors.Normalize(vmin=0.0, vmax=0.090)
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]

    fig = plt.figure(figsize=(WIDTH_IN, 8.15))
    gs_top = gridspec.GridSpec(1, 1, figure=fig, left=0.015, right=0.985, top=0.980, bottom=0.620)
    gs_mid = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.50], left=0.015, right=0.985, top=0.582, bottom=0.318, wspace=0.045)
    gs_bot = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.00, 1.12, 0.96], left=0.075, right=0.985, top=0.258, bottom=0.055, wspace=0.40)

    # --- Panel A: Global Choropleth (Primary Net-Import Exposure Index) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    t_eq = Transformer.from_crs("EPSG:4326", "EPSG:8857", always_xy=True)

    gx, gy = _project_box_outline(-180.0, 180.0, -58.0, 84.0, t_eq, n=120)
    ax_a.fill(gx, gy, facecolor="#EFF6FB", edgecolor="#CBD5E1", linewidth=0.65, zorder=0)
    for lat_g in (-30, 0, 30, 60):
        lx, ly = t_eq.transform(np.linspace(-180, 180, 120), np.full(120, lat_g))
        ax_a.plot(lx, ly, color="#CBD5E1", lw=0.3, ls=":", alpha=0.7, zorder=0.5)
    for lon_g in (-120, -60, 0, 60, 120):
        lx, ly = t_eq.transform(np.full(120, lon_g), np.linspace(-58, 84, 120))
        ax_a.plot(lx, ly, color="#CBD5E1", lw=0.3, ls=":", alpha=0.7, zorder=0.5)

    world_eq = world_w.to_crs("EPSG:8857")
    world_eq.plot(ax=ax_a, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.22, zorder=1)
    world_eq[world_eq["Exposure_net"].notna()].plot(column="Exposure_net", ax=ax_a, cmap=cmap, norm=norm, edgecolor="#475569", lw=0.22, zorder=2)
    _overlay_microstates_50m(ax_a, exp_df, cmap, norm, tiny_isos_global, (-180, 180), (-58, 84), transformer=t_eq, shift_pacific=False, size=20, val_col="Exposure_net")

    bx, by = _project_box_outline(-22.0, 46.5, -35.0, 19.0, t_eq)
    ax_a.plot(bx, by, color="#0072B2", lw=0.85, ls="--", zorder=7)
    blx, bly = t_eq.transform(-19.0, -32.0)
    ax_a.text(blx, bly, "B", fontsize=7.4, fontweight="bold", color="#0072B2", path_effects=halo, zorder=8)

    cx, cy = _project_box_outline(49.0, 180.0, -27.0, 42.0, t_eq)
    ax_a.plot(cx, cy, color="#009E73", lw=0.85, ls="--", zorder=7)
    cx2, cy2 = _project_box_outline(-180.0, -166.0, -27.0, 0.0, t_eq, n=25)
    ax_a.plot(cx2, cy2, color="#009E73", lw=0.85, ls="--", zorder=7)
    clx, cly = t_eq.transform(72.0, -23.5)
    ax_a.text(clx, cly, "C", fontsize=7.4, fontweight="bold", color="#009E73", path_effects=halo, zorder=8)

    # Fixed Libya #6 anchor cleanly inside Libya (17.3E, 26.8N) + Primary Net-Import Top-30 callouts
    global_lbls = [
        ("Sweden* #11", (14.9, 62.2), (-6.0, 72.5)),
        ("Portugal* #15", (-8.3, 39.6), (-36.0, 45.0)),
        ("Libya #6", (17.3, 26.8), (33.5, 31.5)),
        ("Bahamas #27", (-77.4, 25.0), (-52.5, 35.0)),
        ("Haiti #16 / Jamaica #29", (-73.5, 18.7), (-102.0, 8.0)),
        ("St. Kitts #9 / Antigua #20", (-62.3, 17.2), (-42.0, 21.5)),
        ("Barbados #13", (-59.5, 13.2), (-40.0, 5.5)),
    ]
    for txt, (x0, y0), (x1, y1) in global_lbls:
        px0, py0 = t_eq.transform(x0, y0)
        px1, py1 = t_eq.transform(x1, y1)
        ax_a.annotate(
            txt, xy=(px0, py0), xytext=(px1, py1), fontsize=5.35, fontweight="bold", color="#0F172A",
            ha="center", va="center", path_effects=halo,
            arrowprops=dict(arrowstyle="-", color="#334155", lw=0.5, shrinkA=1, shrinkB=2), zorder=9,
        )

    ax_a.set_xlim(gx.min() * 1.01, gx.max() * 1.01)
    ax_a.set_ylim(gy.min() * 1.03, gy.max() * 1.02)
    ax_a.set_aspect("equal")
    ax_a.set_facecolor("#FFFFFF")
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.grid(False)
    ax_a.text(0.0, 0.99, "A", transform=ax_a.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="top", ha="left")

    badge_txt = (
        f"Net-Import Exposure (N = {len(exp_df)})  |  "
        f"Pop. at risk: {top30_lmic_pop:.1f}M in Top-30 Food-Deficit LMICs/SIDS (n={top30_lmic_n}; Top-15: {top15_lmic_pop:.1f}M, n={top15_lmic_n})"
    )
    ax_a.text(
        0.005, 0.005, badge_txt, transform=ax_a.transAxes, fontsize=5.2, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", alpha=0.95, lw=0.55), zorder=8,
    )
    cax_a = inset_axes(ax_a, width="22%", height="4.8%", loc="lower left", bbox_to_anchor=(0.025, 0.145, 1, 1), bbox_transform=ax_a.transAxes)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb_a = fig.colorbar(sm, cax=cax_a, orientation="horizontal")
    cb_a.ax.tick_params(labelsize=5.6, pad=1.0)
    cb_a.set_label("Net-Import Exposure Index", fontsize=5.75, fontweight="semibold", labelpad=1.5)

    # --- Panel B: Africa Hotspots (Net-Import Ranks) ---
    ax_b = fig.add_subplot(gs_mid[0, 0])
    style_map_axes(ax_b, bg="#EFF6FB")
    crs_af = "+proj=laea +lat_0=-7 +lon_0=15 +datum=WGS84 +units=m +no_defs"
    t_af = Transformer.from_crs("EPSG:4326", crs_af, always_xy=True)

    world_af_clip = world_w.cx[-30:56, -40:26].to_crs(crs_af)
    world_af_clip.plot(ax=ax_b, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.3, zorder=1)
    world_af_clip[world_af_clip["Exposure_net"].notna()].plot(column="Exposure_net", ax=ax_b, cmap=cmap, norm=norm, edgecolor="#475569", lw=0.3, zorder=2)
    _overlay_microstates_50m(ax_b, exp_df, cmap, norm, tiny_isos_zoom, (-22, 48), (-35, 19), transformer=t_af, shift_pacific=False, size=26, val_col="Exposure_net")
    ax_b_bx, ax_b_by = _project_box_outline(-22.0, 48.0, -35.0, 19.0, t_af, n=25)
    ax_b.set_xlim(ax_b_bx.min(), ax_b_bx.max())
    ax_b.set_ylim(ax_b_by.min(), ax_b_by.max())
    ax_b.set_aspect("equal")
    ax_b.text(0.0, 1.02, "B", transform=ax_b.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left")
    ax_b.text(0.52, 1.02, "Africa Hotspots (Net-Import Ranks)", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0072B2")
    af_lbls = [
        ("Burkina Faso #10", (-1.2, 12.3), (-10.8, 16.8)),
        ("Côte d'Ivoire #4", (-5.7, 7.5), (-13.5, 3.2)),
        ("Ghana #28", (-1.1, 8.0), (-9.8, -5.8)),
        ("Cameroon #17", (13.6, 7.4), (0.8, -1.5)),
        ("Gabon #14", (11.6, -0.9), (-2.5, -12.2)),
        ("Congo #18", (16.0, -0.7), (3.5, -18.5)),
        ("Djibouti #12", (42.4, 11.8), (40.5, 16.2)),
        ("Rwanda #5", (30.0, -1.9), (40.2, 5.5)),
        ("Zambia #2", (25.4, -13.1), (9.5, -25.5)),
        ("Mozambique #23", (34.7, -18.7), (39.0, -19.5)),
        ("Eswatini #3", (31.4, -26.6), (40.5, -26.4)),
        ("Lesotho #25", (28.2, -29.6), (37.5, -33.2)),
    ]
    for txt, (x0, y0), (x1, y1) in af_lbls:
        px0, py0 = t_af.transform(x0, y0)
        px1, py1 = t_af.transform(x1, y1)
        ax_b.annotate(
            txt, xy=(px0, py0), xytext=(px1, py1), fontsize=5.15, fontweight="bold", color="#0F172A",
            ha="center", va="center", path_effects=halo,
            arrowprops=dict(arrowstyle="-", color="#334155", lw=0.45, shrinkA=1, shrinkB=2), zorder=9,
        )

    # --- Panel C: Indo-Pacific SIDS & Asian Hotspots (Net-Import Ranks) ---
    ax_c = fig.add_subplot(gs_mid[0, 1])
    style_map_axes(ax_c, bg="#EFF6FB")

    world_exp = world_w.explode(index_parts=False).copy()
    bnds = world_exp.geometry.bounds
    c_x = 0.5 * (bnds["minx"] + bnds["maxx"])
    c_y = 0.5 * (bnds["miny"] + bnds["maxy"])
    keep_mask = ((c_x >= 35.0) | (c_x <= -150.0)) & (c_y <= 50.0) & (c_y >= -40.0)
    world_ip = world_exp[keep_mask].copy()
    world_ip["geometry"] = [translate(g, xoff=360.0) if (g.bounds[0] + g.bounds[2]) * 0.5 < -150.0 else g for g in world_ip.geometry]
    world_ip.plot(ax=ax_c, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.3, zorder=1)
    world_ip[world_ip["Exposure_net"].notna()].plot(column="Exposure_net", ax=ax_c, cmap=cmap, norm=norm, edgecolor="#475569", lw=0.3, zorder=2)
    _overlay_microstates_50m(ax_c, exp_df, cmap, norm, tiny_isos_zoom, (45, 194), (-27, 42), transformer=None, shift_pacific=True, size=26, val_col="Exposure_net")
    ax_c.set_xlim(45, 194)
    ax_c.set_ylim(-27, 42)
    ax_c.set_aspect(1.0 / np.cos(np.deg2rad(8.0)))
    ax_c.text(0.0, 1.02, "C", transform=ax_c.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left")
    ax_c.text(0.52, 1.02, "Indo-Pacific SIDS & Asian Hotspots (Net-Import Ranks)", transform=ax_c.transAxes, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#009E73")
    ip_lbls = [
        ("Bhutan #1\n(0.088)", (90.3, 27.5), (71.0, 34.5)),
        ("Sri Lanka #26", (80.7, 7.8), (58.0, 2.5)),
        ("Laos #22", (102.5, 19.5), (86.0, 14.0)),
        ("Macao SAR* #7", (113.5, 22.2), (132.0, 16.5)),
        ("Hong Kong SAR* #19", (114.2, 22.3), (137.0, 26.0)),
        ("South Korea* #30", (128.0, 36.5), (153.5, 36.5)),
        ("New Caledonia #24", (165.6, -21.2), (149.0, -22.5)),
        ("Tonga #21", (184.8, -21.2), (173.5, -24.0)),
        ("Samoa #8\n(0.031)", (187.9, -13.8), (180.5, 2.5)),
    ]
    for txt, xy, xyt in ip_lbls:
        ax_c.annotate(
            txt, xy=xy, xytext=xyt, fontsize=5.15, fontweight="bold", color="#0F172A",
            ha="center", va="center", path_effects=halo,
            arrowprops=dict(arrowstyle="-", color="#334155", lw=0.45, shrinkA=1, shrinkB=2), zorder=9,
        )

    # --- Panel D: 3D Net-Import Vulnerability Matrix ---
    ax_d = fig.add_subplot(gs_bot[0, 0])
    add_panel_label(ax_d, "D", x=-0.28, y=1.05)
    c_d = np.where(
        exp_df["Is_Food_Deficit_LMIC_SIDS"], OKABE_ITO["vermillion"],
        np.where(exp_df["Is_HIC_NonSIDS"] & (exp_df["Dep_net"] > 0), OKABE_ITO["sky_blue"], "#94A3B8"),
    )
    ax_d.scatter(exp_df["Dep_net"] * 100, exp_df["Conc"] * 10000, s=exp_df["Nut"] * 88 + 9, c=c_d, alpha=0.72, edgecolors="#1E293B", lw=0.38, zorder=3)
    ax_d.axvline(50, color="#94A3B8", linestyle=":", lw=0.75)
    ax_d.axhline(2500, color="#DC2626", linestyle=":", lw=0.75)
    # Absolute data-coordinate label targets in guaranteed open pockets (zero label/bubble overlap)
    ann_d = {
        "BTN": ("Bhutan", (81.0, 8950), "right"),
        "SWZ": ("Eswatini", (88.0, 8000), "right"),
        "ZMB": ("Zambia", (46.0, 7950), "left"),
        "SWE": ("Sweden*", (59.0, 5650), "left"),
        "LBY": ("Libya", (82.0, 5250), "left"),
        "RWA": ("Rwanda", (58.0, 3650), "left"),
        "WSM": ("Samoa", (30.0, 3250), "right"),
        "BFA": ("Burkina Faso", (88.0, 3200), "center"),
        "CIV": ("Côte d'Ivoire", (66.0, 2700), "center"),
    }
    for _, r in exp_df[exp_df["ISO3"].isin(ann_d)].iterrows():
        lbl, (tx, ty), ha = ann_d[r["ISO3"]]
        ax_d.annotate(
            lbl, xy=(r["Dep_net"] * 100, r["Conc"] * 10000), xytext=(tx, ty),
            textcoords="data", ha=ha, va="center", fontsize=4.8, fontweight="bold",
            color="#0F172A", bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.45, shrinkB=2.5), zorder=6,
        )
    ax_d.text(2.5, 10200, "Bubble = fish % animal protein", fontsize=4.95, color="#475569", va="top")
    ax_d.set_xlabel("Net Import Dependence (% Supply)", fontweight="semibold", fontsize=6.8)
    ax_d.set_ylabel("Supplier Concentration (HHI)", fontweight="semibold", fontsize=6.8)
    ax_d.set_xlim(-3, 108)
    ax_d.set_ylim(400, 10600)
    ax_d.tick_params(labelsize=6.3)

    # --- Panel E: Primary Top-15 Net-Import Exposure Ranking + Pop at Risk ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    add_panel_label(ax_e, "E", x=-0.38, y=1.05)
    top15 = exp_df.sort_values("Rank_net").head(15).sort_values("Rank_net", ascending=False).copy()
    name_overrides_e = {
        "MAC": "Macao SAR",
        "KNA": "St. Kitts & Nevis",
        "DJI": "Djibouti",
        "BRB": "Barbados",
        "GAB": "Gabon",
        "PRT": "Portugal",
        "CIV": "Côte d'Ivoire",
        "SWZ": "Eswatini",
        "BFA": "Burkina Faso",
        "BTN": "Bhutan",
        "ZMB": "Zambia",
        "RWA": "Rwanda",
        "LBY": "Libya",
        "WSM": "Samoa",
        "SWE": "Sweden",
    }
    labels_e, colors_e = [], []
    for _, r in top15.iterrows():
        iso = str(r["ISO3"]).upper()
        nm = name_overrides_e.get(iso, str(r.get("Area", canon_country(iso))))
        if r["Is_HIC_NonSIDS"]:
            labels_e.append(f"{nm}*")
            colors_e.append(OKABE_ITO["sky_blue"])
        elif r["Low_Intake_Enclave_Flag"]:
            labels_e.append(f"{nm}†")
            colors_e.append(OKABE_ITO["orange"])
        else:
            labels_e.append(nm)
            colors_e.append(OKABE_ITO["vermillion"])
    ye = np.arange(len(top15))
    ax_e.barh(ye, top15["Exposure_net"], color=colors_e, height=0.68, edgecolor="#FFFFFF", lw=0.4)

    for i, (_, r) in enumerate(top15.iterrows()):
        txt_p = _fmt_pop_m(r["Population_M"])
        clr_p = "#0369A1" if r["Is_HIC_NonSIDS"] else "#334155"
        ax_e.text(r["Exposure_net"] + 0.0020, i, txt_p, va="center", ha="left", fontsize=4.9, color=clr_p, fontweight="semibold")

    ax_e.set_xlim(0, 0.120)
    ax_e.set_xticks([0.00, 0.03, 0.06, 0.09])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(labels_e, fontsize=5.65)
    ax_e.set_xlabel("Net-Import Exposure (Pop. right)", fontweight="semibold", fontsize=6.7)
    ax_e.tick_params(axis="x", labelsize=6.3)
    h_e = [
        patches.Patch(facecolor=OKABE_ITO["vermillion"], label="Food-Deficit LMIC/SIDS"),
        patches.Patch(facecolor=OKABE_ITO["orange"], label="Low-Intake (<2g/d)†"),
        patches.Patch(facecolor=OKABE_ITO["sky_blue"], label="High-Income Net Imp.\n& Entrepôts*"),
    ]
    ax_e.legend(loc="lower right", handles=h_e, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.35, borderpad=0.18, labelspacing=0.22)

    # --- Panel F: Scale-Invariance Check (Net-Import Exposure) ---
    ax_f = fig.add_subplot(gs_bot[0, 2])
    add_panel_label(ax_f, "F", x=-0.27, y=1.05)
    x_log = np.log10(exp_df["Imports_USD_Mean_2019_2022"].clip(lower=1.0))
    ax_f.scatter(x_log, exp_df["Exposure_net"], s=14, color=OKABE_ITO["bluish_green"], alpha=0.72, edgecolors="#1E293B", lw=0.35)
    m, b = np.polyfit(x_log, exp_df["Exposure_net"], 1)
    xv = np.linspace(x_log.min(), x_log.max(), 100)
    ax_f.plot(xv, m * xv + b, color="#475569", linestyle="--", lw=0.9)
    rho_net_imp = cv.get("spearman_vs_log_imports_net_importers", cv.get("spearman_vs_log_imports_net117"))
    rho_gross_net = cv.get("spearman_vs_gross_exposure_net_importers", cv.get("spearman_vs_gross_exposure_net117"))
    box_txt = (
        f"Size check: ρ = {cv['spearman_vs_log_imports_all175']:.2f} (r = {cv['pearson_vs_log_imports_all175']:.2f})\n"
        f"Net imp. only: ρ = {rho_net_imp:.2f}\n"
        f"Rank concordance:\n"
        f"  LWE-HHI: ρ = {cv['spearman_vs_lwe_HHI_all175']:.2f}\n"
        f"  Weight-HHI: ρ = {cv['spearman_vs_tonnage_HHI_all175']:.2f}\n"
        f"  Gross Dep. (net): ρ = {rho_gross_net:.2f}"
    )
    ax_f.text(
        0.97, 0.96, box_txt, transform=ax_f.transAxes, fontsize=4.95, color="#0F172A",
        va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#CBD5E1", alpha=0.95, lw=0.5),
    )
    ax_f.set_xlabel(r"$\log_{10}$ Seafood Imports (USD)", fontweight="semibold", fontsize=6.8)
    ax_f.set_ylabel("Net-Import Exposure Index", fontweight="semibold", fontsize=6.8)
    ax_f.set_xlim(5.3, 10.7)
    ax_f.set_ylim(-0.003, 0.105)
    ax_f.tick_params(labelsize=6.3)

    save_one_earth_figure(fig, "Figure_6", is_main=True)


# =============================================================================
# SUPPLEMENTAL FIGURES S1–S10 (Cell Press UPPERCASE labels, 174 mm width)
# =============================================================================
def _proj_box(transformer, lon_min, lon_max, lat_min, lat_max, n_pts=40):
    lons = np.concatenate([np.linspace(lon_min, lon_max, n_pts), np.full(n_pts, lon_max), np.linspace(lon_max, lon_min, n_pts), np.full(n_pts, lon_min)])
    lats = np.concatenate([np.full(n_pts, lat_min), np.linspace(lat_min, lat_max, n_pts), np.full(n_pts, lat_max), np.linspace(lat_max, lat_min, n_pts)])
    return transformer.transform(lons, lats)


def _draw_arc(ax, p0, p1, lw, color, alpha=0.65, rad=0.18, arrow=True, zorder=5, mut=6.0):
    style = "-|>" if arrow else "-"
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", color=color, alpha=alpha, lw=lw, arrowstyle=style, mutation_scale=mut, zorder=zorder))


def build_s1(ap: pd.DataFrame):
    set_cell_style()
    world = gpd.read_file(_geo_50m())
    iso_col = "ADM0_A3" if "ADM0_A3" in world.columns else "ISO_A3"
    world["ISO3"] = world[iso_col].astype(str).str.upper()
    world = world[world["ISO3"] != "ATA"].copy()
    world_ee = world.to_crs("EPSG:8857")
    to_ee = Transformer.from_crs("EPSG:4326", "EPSG:8857", always_xy=True)

    df = ap.copy()
    df["Exp_Map"] = df["Exporter_ISO3"].replace({"S19": "TWN"})
    df["Imp_Map"] = df["Importer_ISO3"].replace({"S19": "TWN"})
    n_yrs = df["Year"].nunique()

    exp_ann = (df.groupby("Exp_Map")["Value_Real_USD"].sum() / 1e9 / n_yrs).rename("Ann_Real_bn")
    imp_ann = (df.groupby("Imp_Map")["Value_Real_USD"].sum() / 1e9 / n_yrs).rename("Ann_Imp_bn")
    bal_df = pd.concat([exp_ann, imp_ann], axis=1).fillna(0.0).reset_index().rename(columns={"index": "ISO3"})
    bal_df["Net_Bal_bn"] = bal_df["Ann_Real_bn"] - bal_df["Ann_Imp_bn"]

    va_forms = {"Fillet & Meat", "Prepared / Preserved / Canned", "Smoked / Cured / Dried / Salted"}
    va_exp = (df[df["Processing_Form"].isin(va_forms)].groupby("Exp_Map")["Value_Real_USD"].sum() / 1e9 / n_yrs).rename("VA_bn")
    bal_df = bal_df.merge(va_exp, left_on="ISO3", right_index=True, how="left")
    bal_df["VA_bn"] = bal_df["VA_bn"].fillna(0.0)
    bal_df["VA_Share"] = np.where(bal_df["Ann_Real_bn"] >= 0.05, 100.0 * bal_df["VA_bn"] / bal_df["Ann_Real_bn"], np.nan)

    w_ee = world_ee.merge(bal_df, on="ISO3", how="left")
    w_50 = world.merge(bal_df, on="ISO3", how="left")

    corr_all = (df.groupby(["Exp_Map", "Imp_Map"])["Value_Real_USD"].sum() / 1e9 / n_yrs).reset_index()
    corr_all = corr_all[corr_all["Exp_Map"] != corr_all["Imp_Map"]].copy()

    eu_set = {"NOR","POL","DNK","SWE","NLD","DEU","FRA","ESP","ITA","GBR","ISL","PRT","IRL","BEL","LTU","GRC","FIN","FRO","RUS","CHE","AUT"}
    asia_set = {"CHN","JPN","KOR","VNM","THA","IND","IDN","RUS","TWN","MYS","PHL","HKG","SGP","MMR","BGD","KHM"}

    inter_mask = ~((corr_all["Exp_Map"].isin(eu_set) & corr_all["Imp_Map"].isin(eu_set)) | (corr_all["Exp_Map"].isin(asia_set) & corr_all["Imp_Map"].isin(asia_set)))
    corr_inter = corr_all[inter_mask].sort_values("Value_Real_USD", ascending=False).head(18)
    eu_core = {"NOR","POL","DNK","SWE","NLD","DEU","FRA","ESP","ITA","GBR","ISL","PRT","IRL","BEL","LTU"}
    corr_eu = corr_all[corr_all["Exp_Map"].isin(eu_core) & corr_all["Imp_Map"].isin(eu_core)].sort_values("Value_Real_USD", ascending=False).head(12)
    asia_core = {"CHN","JPN","KOR","VNM","THA","IND","IDN","RUS","TWN","PHL","HKG","SGP","MMR","BGD"}
    corr_asia = corr_all[corr_all["Exp_Map"].isin(asia_core) & corr_all["Imp_Map"].isin(asia_core)].sort_values("Value_Real_USD", ascending=False).head(12)

    hub_coords = {
        "NOR": (9.2, 61.5), "CHN": (106.0, 34.5), "USA": (-97.5, 39.0), "JPN": (138.5, 36.2),
        "CHL": (-71.3, -33.5), "IND": (78.8, 21.0), "VNM": (107.8, 13.8), "NLD": (5.4, 52.3),
        "DEU": (10.4, 51.0), "ECU": (-78.2, -1.6), "RUS": (78.0, 60.0), "CAN": (-103.0, 55.0),
        "THA": (101.2, 15.2), "SWE": (15.8, 62.5), "GBR": (-1.8, 53.6), "ESP": (-3.7, 40.3),
        "FRA": (2.3, 46.6), "ITA": (12.6, 42.3), "KOR": (127.8, 36.2), "DNK": (9.6, 56.1),
        "POL": (19.3, 52.1), "ISL": (-18.5, 64.9), "PRT": (-8.1, 39.6), "BEL": (4.5, 50.6),
        "LTU": (23.9, 55.3), "IDN": (113.9, -1.8), "MEX": (-102.5, 23.6), "HKG": (114.2, 22.3),
        "PHL": (121.8, 12.8), "MMR": (96.2, 20.5), "BGD": (90.3, 23.8), "MAR": (-7.1, 31.8),
    }

    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    fig = plt.figure(figsize=(WIDTH_IN, 4.90))

    # Panel A (identical 0.478 x 0.372 submap frame across all four panels A-D)
    ax_a = fig.add_axes([0.012, 0.580, 0.478, 0.372])
    style_map_axes(ax_a, bg="#F8FAFC")
    world_ee.plot(ax=ax_a, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.22, zorder=1)
    w_ee[w_ee["Ann_Real_bn"].fillna(0) > 0].plot(column="Ann_Real_bn", ax=ax_a, cmap="YlGnBu", edgecolor="#94A3B8", lw=0.22, vmin=0, vmax=14.0, zorder=2)
    max_inter = corr_inter["Value_Real_USD"].max()
    arc_rad_map = {
        ("CHN", "USA"): -0.14, ("IND", "USA"): -0.18, ("THA", "USA"): -0.22, ("VNM", "USA"): -0.25,
        ("IDN", "USA"): -0.28, ("USA", "JPN"): -0.22, ("USA", "CHN"): -0.16, ("CAN", "JPN"): -0.18,
        ("ECU", "CHN"): +0.20, ("CHL", "JPN"): +0.22, ("CAN", "USA"): +0.22, ("USA", "CAN"): +0.22,
        ("MEX", "USA"): -0.18, ("ECU", "USA"): -0.18, ("CHL", "USA"): -0.16, ("NOR", "USA"): -0.18,
        ("NOR", "JPN"): -0.18, ("MAR", "ESP"): +0.22,
    }
    for _, r in corr_inter.iterrows():
        s, d, val = r["Exp_Map"], r["Imp_Map"], r["Value_Real_USD"]
        if s not in hub_coords or d not in hub_coords:
            continue
        lon0, lat0 = hub_coords[s]
        lon1, lat1 = hub_coords[d]
        lw = float(np.clip((val / max_inter) * 1.9 + 0.45, 0.45, 2.35))
        _draw_arc(ax_a, to_ee.transform(lon0, lat0), to_ee.transform(lon1, lat1), lw, OKABE_ITO["blue"], alpha=0.58, rad=arc_rad_map.get((s, d), 0.20 if (lon1 - lon0) >= 0 else -0.20), arrow=True, zorder=5, mut=5.5)

    bx_eu, by_eu = _proj_box(to_ee, -28.0, 41.4, 35.0, 70.0)
    ax_a.plot(bx_eu, by_eu, ls="--", lw=0.8, color="#D55E00", zorder=7)
    ax_a.text(*to_ee.transform(-24, 41), "C", fontsize=6.8, fontweight="bold", color="#D55E00", path_effects=halo, zorder=8)

    bx_as, by_as = _proj_box(to_ee, 66.0, 151.0, -11.0, 55.0)
    ax_a.plot(bx_as, by_as, ls="--", lw=0.8, color="#009E73", zorder=7)
    ax_a.text(*to_ee.transform(70, 49), "D", fontsize=6.8, fontweight="bold", color="#009E73", path_effects=halo, zorder=8)

    lbl_a = {
        "CAN": (0, 1.0e6), "USA": (-1.5e6, -1.2e6), "ECU": (-1.9e6, -0.3e6), "CHL": (-1.5e6, -0.5e6),
        "NOR": (-1.8e6, 0.9e6), "RUS": (0, 1.05e6), "CHN": (-0.6e6, 0.75e6), "IND": (-1.5e6, -0.9e6),
        "THA": (-1.5e6, -0.8e6), "VNM": (1.6e6, -0.8e6), "IDN": (1.1e6, -1.2e6), "JPN": (1.7e6, 0.2e6),
    }
    for iso, (dx, dy) in lbl_a.items():
        x, y = to_ee.transform(*hub_coords[iso])
        ax_a.plot(x, y, marker="o", ms=2.4, color=OKABE_ITO["vermillion"], markeredgecolor="#FFFFFF", markeredgewidth=0.5, zorder=8)
        ax_a.text(x + dx, y + dy, canon_country(iso).replace("United States", "USA"), fontsize=5.1, fontweight="bold", color="#0F172A", ha="center", va="center", path_effects=halo, zorder=9)

    leg_handles = [Line2D([0], [0], color=OKABE_ITO["blue"], lw=0.45 + (v / max_inter) * 1.9, label=f"${v:.1f}B/yr") for v in (0.5, 1.5, 3.0)]
    ax_a.legend(handles=leg_handles, title="Corridor", title_fontsize=5.0, fontsize=4.9, loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.92, borderpad=0.25)
    ax_a.set_xlim(-1.64e7, 1.66e7)
    ax_a.set_ylim(-7.8e6, 1.05e7)
    ax_a.set_aspect("equal", adjustable="datalim")
    ax_a.text(0.0, 1.020, "A", transform=ax_a.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left")
    ax_a.text(0.055, 1.020, "Export Turnover & Intercontinental Corridors (1995–2024)", transform=ax_a.transAxes, fontsize=6.4, fontweight="bold", color="#0F172A", va="bottom", ha="left")

    sm_a = mpl.cm.ScalarMappable(cmap="YlGnBu", norm=mpl.colors.Normalize(vmin=0, vmax=14.0))
    sm_a.set_array([])
    cax_a = fig.add_axes([0.052, 0.546, 0.398, 0.019])
    cb_a = fig.colorbar(sm_a, cax=cax_a, orientation="horizontal")
    cb_a.ax.tick_params(labelsize=5.8)
    cb_a.set_label("Mean Annual Real Export Turnover (2015 USD bn/yr)", fontsize=6.0, fontweight="semibold", labelpad=1.5)

    # Panel B
    ax_b = fig.add_axes([0.510, 0.580, 0.478, 0.372])
    style_map_axes(ax_b, bg="#F8FAFC")
    norm_b = mpl.colors.SymLogNorm(linthresh=0.45, linscale=0.65, vmin=-14.0, vmax=14.0)
    world_ee.plot(ax=ax_b, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.22, zorder=1)
    w_ee[w_ee["Net_Bal_bn"].notna()].plot(column="Net_Bal_bn", ax=ax_b, cmap="RdBu", norm=norm_b, edgecolor="#64748B", lw=0.22, zorder=2)
    bal_map = dict(zip(bal_df["ISO3"], bal_df["Net_Bal_bn"]))
    lbl_b = [
        ("NOR", (8.5, 62.0), (-2.9e6, 0.95e6)), ("CAN", (-103.0, 56.0), (-0.3e6, 1.15e6)),
        ("USA", (-97.5, 39.5), (-2.2e6, -1.2e6)), ("ECU", (-78.2, -1.6), (-2.6e6, -0.3e6)),
        ("CHL", (-71.3, -33.5), (-2.3e6, -0.4e6)), ("ESP", (-3.7, 40.3), (-2.8e6, -0.5e6)),
        ("FRA", (2.3, 46.6), (-2.9e6, 0.55e6)), ("ITA", (12.6, 42.3), (1.4e6, -1.5e6)),
        ("DEU", (10.4, 51.0), (2.2e6, 0.45e6)), ("RUS", (78.0, 60.0), (0.0, 1.25e6)),
        ("IND", (78.8, 21.0), (-2.4e6, -1.6e6)), ("CHN", (106.0, 34.5), (-1.2e6, 0.85e6)),
        ("THA", (101.2, 15.2), (1.6e6, -0.9e6)), ("IDN", (113.9, -1.8), (0.2e6, -1.65e6)),
        ("JPN", (138.5, 36.2), (0.4e6, -1.65e6)),  # Pulled inside map frame so never clips right border
    ]
    for iso, lonlat, (dx, dy) in lbl_b:
        x, y = to_ee.transform(*lonlat)
        val = bal_map.get(iso, 0.0)
        clr = "#053061" if val > 0 else "#67001F"
        short_nm = "USA" if iso == "USA" else canon_country(iso)
        sign_str = "+" if val >= 0 else "-"
        ax_b.annotate(f"{short_nm} {sign_str}${abs(val):.1f}B", xy=(x, y), xytext=(x + dx, y + dy), fontsize=4.8, fontweight="bold", color=clr, ha="center", va="center", path_effects=halo, arrowprops=dict(arrowstyle="-", color="#475569", lw=0.45), zorder=9)

    ax_b.set_xlim(-1.64e7, 1.66e7)
    ax_b.set_ylim(-7.8e6, 1.05e7)
    ax_b.set_aspect("equal", adjustable="datalim")
    ax_b.text(0.0, 1.020, "B", transform=ax_b.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left")
    ax_b.text(0.055, 1.020, "Global Net Real Trade Balance (Exports − Imports)", transform=ax_b.transAxes, fontsize=6.4, fontweight="bold", color="#0F172A", va="bottom", ha="left")

    sm_b = mpl.cm.ScalarMappable(cmap="RdBu", norm=norm_b)
    sm_b.set_array([])
    cax_b = fig.add_axes([0.550, 0.546, 0.398, 0.019])
    cb_b = fig.colorbar(sm_b, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([-12, -4, -1, 0, 1, 4, 12])
    cb_b.ax.set_xticklabels(["-12", "-4", "-1", "0", "+1", "+4", "+12"])
    cb_b.ax.tick_params(labelsize=5.8)
    cb_b.set_label("Net Real Balance: Importer (−) vs. Exporter (+) [2015 USD bn/yr]", fontsize=6.0, fontweight="semibold", labelpad=1.5)

    cmap_va = plt.get_cmap("PuBuGn")
    norm_va = mpl.colors.Normalize(vmin=0.0, vmax=100.0)
    va_map = dict(zip(bal_df["ISO3"], bal_df["VA_Share"]))

    # Panel C
    ax_c = fig.add_axes([0.012, 0.082, 0.478, 0.372])
    style_map_axes(ax_c, bg="#F8FAFC")
    w_50.plot(ax=ax_c, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.3, zorder=1)
    w_50[w_50["VA_Share"].notna()].plot(column="VA_Share", ax=ax_c, cmap=cmap_va, norm=norm_va, edgecolor="#475569", lw=0.35, zorder=2)
    max_eu = corr_eu["Value_Real_USD"].max()
    for _, r in corr_eu.iterrows():
        s, d, val = r["Exp_Map"], r["Imp_Map"], r["Value_Real_USD"]
        if s in hub_coords and d in hub_coords:
            lw = float(np.clip((val / max_eu) * 1.8 + 0.45, 0.45, 2.25))
            _draw_arc(ax_c, hub_coords[s], hub_coords[d], lw, OKABE_ITO["vermillion"], alpha=0.72, rad=0.22, arrow=True, zorder=6, mut=5.5)

    eu_lbls = [
        ("ISL", (-18.5, 64.9), (-16.0, 68.0), "Iceland"), ("NOR", (9.2, 61.5), (-0.5, 64.5), "Norway"),
        ("SWE", (15.8, 62.5), (24.5, 65.8), "Sweden"), ("DNK", (9.6, 56.1), (2.5, 58.2), "Denmark"),
        ("GBR", (-1.8, 53.6), (-13.5, 56.0), "UK"), ("NLD", (5.4, 52.3), (-8.0, 52.5), "Netherlands"),
        ("BEL", (4.5, 50.6), (-6.5, 48.5), "Belgium"), ("DEU", (10.4, 51.0), (17.0, 48.0), "Germany"),
        ("POL", (19.3, 52.1), (27.2, 53.3), "Poland"), ("LTU", (23.9, 55.3), (29.0, 58.2), "Lithuania"),
        ("FRA", (2.3, 46.6), (-10.0, 44.8), "France"), ("PRT", (-8.1, 39.6), (-17.5, 40.5), "Portugal"),
        ("ESP", (-3.7, 40.3), (-4.0, 36.4), "Spain"), ("ITA", (12.6, 42.3), (19.5, 39.0), "Italy"),
    ]
    for iso, xy, xyt, nm in eu_lbls:
        pct = va_map.get(iso, np.nan)
        lbl = f"{nm} ({pct:.0f}%)" if np.isfinite(pct) else nm
        ax_c.plot(*xy, marker="o", ms=2.4, color="#0F172A", markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=8)
        ax_c.annotate(lbl, xy=xy, xytext=xyt, fontsize=4.9, fontweight="bold", color="#0F172A", ha="center", va="center", path_effects=halo, arrowprops=dict(arrowstyle="-", color="#334155", lw=0.4), zorder=9)
    ax_c.set_xlim(-35.0, 68.0)
    ax_c.set_ylim(34.8, 69.6)
    ax_c.set_aspect(1.0 / np.cos(np.deg2rad(53.0)), adjustable="datalim")
    ax_c.text(0.0, 1.020, "C", transform=ax_c.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left")
    ax_c.text(0.055, 1.020, "Europe: Value-Added Share & Top 12 Links", transform=ax_c.transAxes, fontsize=6.4, fontweight="bold", color="#D55E00", va="bottom", ha="left")

    # Panel D
    ax_d = fig.add_axes([0.510, 0.082, 0.478, 0.372])
    style_map_axes(ax_d, bg="#F8FAFC")
    w_50.plot(ax=ax_d, color="#E2E8F0", edgecolor="#FFFFFF", lw=0.3, zorder=1)
    w_50[w_50["VA_Share"].notna()].plot(column="VA_Share", ax=ax_d, cmap=cmap_va, norm=norm_va, edgecolor="#475569", lw=0.35, zorder=2)
    hub_asia = dict(hub_coords)
    hub_asia["RUS"] = (132.0, 44.5)
    max_as = corr_asia["Value_Real_USD"].max()
    for _, r in corr_asia.iterrows():
        s, d, val = r["Exp_Map"], r["Imp_Map"], r["Value_Real_USD"]
        if s in hub_asia and d in hub_asia:
            lw = float(np.clip((val / max_as) * 1.9 + 0.45, 0.45, 2.35))
            _draw_arc(ax_d, hub_asia[s], hub_asia[d], lw, OKABE_ITO["vermillion"], alpha=0.72, rad=0.20, arrow=True, zorder=6, mut=5.5)

    as_lbls = [
        ("RUS", (132.0, 44.5), (123.0, 51.0), "Russia"), ("CHN", (106.0, 34.5), (95.0, 38.5), "China"),
        ("KOR", (127.8, 36.2), (122.0, 42.8), "South Korea"), ("JPN", (138.5, 36.2), (141.0, 26.5), "Japan"),
        ("HKG", (114.2, 22.3), (124.0, 19.5), "Hong Kong"), ("PHL", (121.8, 12.8), (136.5, 11.0), "Philippines"),
        ("VNM", (107.8, 13.8), (115.5, 6.5), "Vietnam"), ("THA", (101.2, 15.2), (90.5, 11.2), "Thailand"),
        ("MMR", (96.2, 20.5), (87.5, 24.5), "Myanmar"), ("BGD", (90.3, 23.8), (78.0, 30.0), "Bangladesh"),
        ("IND", (78.8, 21.0), (67.0, 13.0), "India"), ("IDN", (113.9, -1.8), (110.0, -7.8), "Indonesia"),
    ]
    for iso, xy, xyt, nm in as_lbls:
        pct = va_map.get(iso, np.nan)
        lbl = f"{nm} ({pct:.0f}%)" if np.isfinite(pct) else nm
        ax_d.plot(*xy, marker="o", ms=2.4, color="#0F172A", markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=8)
        ax_d.annotate(lbl, xy=xy, xytext=xyt, fontsize=4.9, fontweight="bold", color="#0F172A", ha="center", va="center", path_effects=halo, arrowprops=dict(arrowstyle="-", color="#334155", lw=0.4), zorder=9)
    ax_d.set_xlim(54.0, 179.5)
    ax_d.set_ylim(-11.0, 55.0)
    ax_d.set_aspect(1.0 / np.cos(np.deg2rad(22.0)), adjustable="datalim")
    ax_d.text(0.0, 1.020, "D", transform=ax_d.transAxes, fontsize=9.8, fontweight="bold", color="#000000", va="bottom", ha="left")
    ax_d.text(0.055, 1.020, "Asia: Value-Added Share & Top 12 Links", transform=ax_d.transAxes, fontsize=6.4, fontweight="bold", color="#009E73", va="bottom", ha="left")

    sm_va = mpl.cm.ScalarMappable(cmap=cmap_va, norm=norm_va)
    sm_va.set_array([])
    cax_va = fig.add_axes([0.200, 0.048, 0.600, 0.019])
    cb_va = fig.colorbar(sm_va, cax=cax_va, orientation="horizontal")
    cb_va.ax.tick_params(labelsize=5.8)
    cb_va.set_label("Value-Added Processing Share of Exports (%; Major Exporters >= $0.05B/yr)", fontsize=6.1, fontweight="semibold", labelpad=1.5)

    save_one_earth_figure(fig, "Figure_S1", is_main=False)


def build_s2(ap: pd.DataFrame, reg_map: pd.DataFrame):
    set_cell_style()
    df = ap.merge(reg_map, left_on="Importer_ISO3", right_on="ISO3", how="left")
    df["Dest_Bloc"] = df["Bloc_Canon"].fillna("Other / Oceanic Territories")
    top10_exp = df.groupby("Exporter_ISO3")["Value_Real_USD"].sum().nlargest(10).index.tolist()
    top9_sp = df.groupby("Species_Group")["Value_Real_USD"].sum().nlargest(9).index.tolist()

    df["T0"] = np.where(df["Exporter_ISO3"].isin(top10_exp), df["Exporter_ISO3"].map(canon_country), "Other Exporters")
    df["T1"] = df["Processing_Form"].replace({"Prepared / Preserved / Canned": "Prepared/Canned", "Smoked / Cured / Dried / Salted": "Smoked/Cured", "Roes, Livers & Flours": "Roes & Flours"})
    sp_short = {
        "Atlantic & Pacific Salmon": "Salmon", "Shrimp & Prawns": "Shrimp & Prawns", "Cod, Hake, Pollock & Whitefish": "Whitefish",
        "Bluefin Tuna & Major Tunas": "Tunas", "Crabs, Lobsters & Other Crustaceans": "Crabs & Lobsters", "Squid, Cuttlefish & Octopus": "Cephalopods",
        "Herring, Sardines & Small Pelagics": "Small Pelagics", "Mussels, Oysters & Bivalves": "Bivalves", "Other Marine & Freshwater Finfish": "Other Finfish",
    }
    df["T2"] = np.where(df["Species_Group"].isin(top9_sp), df["Species_Group"].map(sp_short), "Other Species")
    top6_bl = df.groupby("Dest_Bloc")["Value_Real_USD"].sum().nlargest(6).index.tolist()
    df["T3"] = np.where(df["Dest_Bloc"].isin(top6_bl), df["Dest_Bloc"].map(lambda x: BLOC_SHORT.get(x, x)), "Other Blocs")

    tiers = ["T0", "T1", "T2", "T3"]
    tier_titles = ["Tier 1: Top Exporters", "Tier 2: Processing Forms", "Tier 3: Commercial Species", "Tier 4: Importer Blocs"]
    tier_colors = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"], OKABE_ITO["reddish_purple"]]

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.40))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03)
    ax.axis("off")

    xs = [0.12, 0.38, 0.64, 0.87]
    bar_w = 0.020
    node_pos = {}
    gap = 0.015
    totals = {}

    for ti, col in enumerate(tiers):
        s = df.groupby(col)["Value_Real_USD"].sum().sort_values(ascending=False) / 1e9
        totals[col] = s
        tot_s = s.sum()
        usable_h = 0.86 - gap * (len(s) - 1)
        y_top = 0.92
        for nm, val in s.items():
            h = max(0.010, (val / tot_s) * usable_h)
            y0 = y_top - h
            node_pos[(col, nm)] = [xs[ti], y0, y_top, val]
            ax.add_patch(patches.FancyBboxPatch((xs[ti], y0), bar_w, h, boxstyle="round,pad=0.001", facecolor=tier_colors[ti], edgecolor="#1E293B", lw=0.5, zorder=4))
            ha = "right" if ti == 0 else ("left" if ti == 3 else "center")
            lx = xs[ti] - 0.010 if ti == 0 else (xs[ti] + bar_w + 0.010 if ti == 3 else xs[ti] + bar_w / 2)
            ly = (y0 + y_top) / 2
            lbl_txt = f"{nm} (${val:,.0f}B)" if ti in (0, 3) else f"{nm}"
            bbox_s = dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.84) if ti in (1, 2) else None
            ax.text(lx, ly, lbl_txt, ha=ha, va="center", fontsize=5.8, fontweight="semibold", color="#0F172A", bbox=bbox_s, zorder=6, parse_math=False)
            y_top = y0 - gap
        ax.text(xs[ti] + bar_w / 2, 0.985, tier_titles[ti], ha="center", va="top", fontsize=6.8, fontweight="bold", color=tier_colors[ti])

    for ti in range(3):
        c_src, c_dst = tiers[ti], tiers[ti + 1]
        flows = df.groupby([c_src, c_dst])["Value_Real_USD"].sum().reset_index()
        flows["Val_B"] = flows["Value_Real_USD"] / 1e9
        tot_all = totals[c_src].sum()
        usable_src = 0.86 - gap * (len(totals[c_src]) - 1)
        usable_dst = 0.86 - gap * (len(totals[c_dst]) - 1)
        src_cursor = {k: node_pos[(c_src, k)][2] for k in totals[c_src].index}
        dst_cursor = {k: node_pos[(c_dst, k)][2] for k in totals[c_dst].index}
        for _, r in flows.sort_values("Val_B", ascending=False).iterrows():
            s_nm, d_nm, v = r[c_src], r[c_dst], r["Val_B"]
            if v < 3.0:
                continue
            hs = (v / tot_all) * usable_src
            hd = (v / tot_all) * usable_dst
            sy1, sy0 = src_cursor[s_nm], src_cursor[s_nm] - hs
            src_cursor[s_nm] = sy0
            dy1, dy0 = dst_cursor[d_nm], dst_cursor[d_nm] - hd
            dst_cursor[d_nm] = dy0
            x0, x1 = xs[ti] + bar_w, xs[ti + 1]
            xm = (x0 + x1) / 2
            verts = [(x0, sy1), (xm, sy1), (xm, dy1), (x1, dy1), (x1, dy0), (xm, dy0), (xm, sy0), (x0, sy0), (x0, sy1)]
            codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=tier_colors[ti], edgecolor="none", alpha=0.23, zorder=2))

    ax.set_xlim(-0.08, 1.09)
    ax.set_ylim(-0.04, 1.01)
    save_one_earth_figure(fig, "Figure_S2", is_main=False)


def build_s3(reg_map: pd.DataFrame):
    set_cell_style()
    mp = pd.read_parquet(_master_parquet(), columns=["Year", "Trade_Flow", "Reporter_ISO3", "Partner_ISO3", "HS6_Code", "Trade_Value_USD"])
    mp = mp[(mp["Year"] <= 2024) & (mp["Trade_Flow"] == "Export") & (~mp["HS6_Code"].astype(str).isin(NON_FOOD_HS_ALL))].copy()
    reg_clean = reg_map.copy()
    reg_clean.loc[reg_clean["ISO3"] == "S19", "Bloc_Canon"] = "East Asia & Pacific"
    reg_clean.loc[reg_clean["ISO3"] == "E19", "Bloc_Canon"] = "Europe (EU-27, EFTA & Other)"
    mp = mp[mp["Partner_ISO3"] != "X1"].copy()
    mp = mp.merge(reg_clean, left_on="Reporter_ISO3", right_on="ISO3", how="left").rename(columns={"Bloc_Canon": "R_Bloc"})
    mp = mp.merge(reg_clean, left_on="Partner_ISO3", right_on="ISO3", how="left").rename(columns={"Bloc_Canon": "P_Bloc"})
    mp["R_Bloc"] = mp["R_Bloc"].fillna("Other / Oceanic Territories")
    mp["P_Bloc"] = mp["P_Bloc"].fillna("Other / Oceanic Territories")

    bloc_order = [
        "Europe (EU-27, EFTA & Other)", "East Asia & Pacific", "North America", "Latin America & Caribbean",
        "South Asia", "Eurasia & Post-Soviet", "Middle East & North Africa", "Sub-Saharan Africa",
    ]
    short_names = [BLOC_SHORT[b] for b in bloc_order]
    mat = (mp.groupby(["R_Bloc", "P_Bloc"])["Trade_Value_USD"].sum().unstack(fill_value=0) / 1e9).reindex(index=bloc_order, columns=bloc_order, fill_value=0.0)

    epochs = [
        ("Period 1\n(1988–00)", range(1988, 2001)),
        ("Period 2\n(2001–08)", range(2001, 2009)),
        ("Period 3\n(2009–19)", range(2009, 2020)),
        ("Period 4\n(2020–24)", range(2020, 2025)),
    ]
    intra_rows = []
    for e_lbl, yrs in epochs:
        sub = mp[mp["Year"].isin(yrs)]
        tot_b = sub.groupby("R_Bloc")["Trade_Value_USD"].sum()
        in_b = sub[sub["R_Bloc"] == sub["P_Bloc"]].groupby("R_Bloc")["Trade_Value_USD"].sum()
        for b in bloc_order:
            t_val, i_val = tot_b.get(b, 0.0), in_b.get(b, 0.0)
            intra_rows.append({"Epoch": e_lbl, "Bloc": b, "Share": (i_val / t_val * 100.0) if t_val > 0 else 0.0})
    df_intra = pd.DataFrame(intra_rows)

    fig = plt.figure(figsize=(WIDTH_IN, 3.30))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], left=0.115, right=0.980, top=0.905, bottom=0.205, wspace=0.33)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    add_panel_label(ax1, "A", x=-0.27, y=1.04)
    im = ax1.imshow(mat.values, cmap="YlGnBu", aspect="auto")
    ax1.grid(False)
    ax1.set_xticks(np.arange(len(short_names)))
    ax1.set_yticks(np.arange(len(short_names)))
    ax1.set_xticklabels(short_names, rotation=34, ha="right", fontsize=6.1)
    ax1.set_yticklabels(short_names, fontsize=6.1)
    vmax = mat.values.max()
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            val = mat.values[i, j]
            ax1.text(j, i, f"{val:.0f}" if val >= 100 else f"{val:.1f}", ha="center", va="center", fontsize=5.3, fontweight="semibold", color="#FFFFFF" if val > vmax * 0.48 else "#0F172A")
    ax1.set_xlabel("Destination Importer Bloc", fontweight="semibold", fontsize=7.2)
    ax1.set_ylabel("Origin Exporter Bloc", fontweight="semibold", fontsize=7.2)
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.035)
    cb.set_label("Cumulative Trade, 1988–2024 (USD bn)", fontsize=6.4)
    cb.ax.tick_params(labelsize=6.0)

    add_panel_label(ax2, "B", x=-0.20, y=1.04)
    x_ep = np.arange(len(epochs))
    for b in bloc_order:
        sub = df_intra[df_intra["Bloc"] == b]
        ax2.plot(x_ep, sub["Share"].values, marker="o", lw=1.45, ms=3.2, color=BLOC_COLORS[b], label=BLOC_SHORT[b])
    ax2.set_xticks(x_ep)
    ax2.set_xticklabels([e[0] for e in epochs], fontsize=6.4)
    ax2.set_ylim(-2, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Institutional Era", fontweight="semibold", fontsize=7.2)
    ax2.set_ylabel("Intra-Bloc Export Share (%)", fontweight="semibold", fontsize=7.2)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.35, borderpad=0.22, columnspacing=0.65)

    save_one_earth_figure(fig, "Figure_S3", is_main=False)


def build_s4(ap: pd.DataFrame):
    set_cell_style()
    sp_tax = pd.read_csv(_in("config/species_taxonomy_master.csv"))
    sp_tl = sp_tax.groupby("Species_Group")["Calibrated_Trophic_Level"].mean().to_dict()
    cpi = pd.read_csv(_in("config/deflators/us_cpi_u_annual.csv", "deflators/us_cpi_u_annual.csv")).set_index("year")["cpi_u"]

    mp18 = pd.read_parquet(_master_parquet(), columns=["Year", "Trade_Flow", "HS6_Code", "Species_Group", "Processing_Form", "Trade_Value_USD", "Weight_KG"])
    mp18 = mp18[(mp18["Year"].between(2018, 2024)) & (mp18["Trade_Flow"] == "Export") & (mp18["Weight_KG"] > 0) & (~mp18["HS6_Code"].astype(str).isin(NON_FOOD_HS_ALL))].copy()
    mp18["Real_USD"] = mp18["Trade_Value_USD"] * (cpi.loc[2015] / mp18["Year"].map(cpi))
    form_map_s4 = {
        "Fresh / Chilled Whole Round": "Fresh / Chilled",
        "Live / Fresh / Chilled Shellfish": "Fresh / Chilled",
        "Frozen Whole Round": "Frozen",
        "Fresh / Chilled Fillet & Meat": "Fillet & Meat",
        "Frozen Fillet & Meat": "Fillet & Meat",
        "Prepared / Preserved / Canned": "Prepared / Preserved / Canned",
    }
    mp18["Form_Std"] = mp18["Processing_Form"].map(form_map_s4)

    df_18 = ap[(ap["Year"] >= 2018) & (ap["Has_Qty"])].copy()
    sp_list = [
        ("Atlantic & Pacific Salmon", "Salmon"),
        ("Bluefin Tuna & Major Tunas", "Tunas"),
        ("Shrimp & Prawns", "Shrimp &\nPrawns"),
        ("Cod, Hake, Pollock & Whitefish", "Whitefish"),
        ("Herring, Sardines & Small Pelagics", "Small\nPelagics"),
    ]
    forms_a = ["Fresh / Chilled", "Frozen", "Fillet & Meat", "Prepared / Preserved / Canned"]
    form_short = {"Fresh / Chilled": "Fresh/Chilled", "Frozen": "Frozen", "Fillet & Meat": "Fillet & Meat", "Prepared / Preserved / Canned": "Prepared/Canned"}

    sh = ap.groupby(["Year", "Processing_Form"])["Value_Real_USD"].sum().unstack(fill_value=0)
    sh_pct = sh.div(sh.sum(axis=1), axis=0) * 100.0
    form_stack_order = ["Frozen", "Fresh / Chilled", "Fillet & Meat", "Prepared / Preserved / Canned", "Smoked / Cured / Dried / Salted", "Live", "Roes, Livers & Flours"]

    df_q = ap[ap["Has_Qty"]].copy()
    sp_uv = df_q.groupby("Species_Group").agg(V=("Value_Real_USD", "sum"), Q=("Quantity_t", "sum")).reset_index()
    sp_uv["UV"] = sp_uv["V"] / (sp_uv["Q"] * 1000.0)
    sp_uv["TL"] = sp_uv["Species_Group"].map(sp_tl)
    sp_uv["V_bn"] = sp_uv["V"] / 1e9

    hubs = ["THA", "POL", "VNM", "CHN", "NLD", "ESP", "DEU"]
    exp_u = df_18[df_18["Exporter_ISO3"].isin(hubs)].groupby("Exporter_ISO3").agg(V=("Value_Real_USD", "sum"), Q=("Quantity_t", "sum"))
    imp_u = df_18[df_18["Importer_ISO3"].isin(hubs)].groupby("Importer_ISO3").agg(V=("Value_Real_USD", "sum"), Q=("Quantity_t", "sum"))
    rent = pd.DataFrame({
        "ISO3": hubs,
        "UV_X": [exp_u.loc[i, "V"] / (exp_u.loc[i, "Q"] * 1000.0) for i in hubs],
        "UV_M": [imp_u.loc[i, "V"] / (imp_u.loc[i, "Q"] * 1000.0) for i in hubs],
    })
    rent["Spread_Pct"] = (rent["UV_X"] - rent["UV_M"]) / rent["UV_M"] * 100.0
    rent["Name"] = rent["ISO3"].map(canon_country)
    rent = rent.sort_values("Spread_Pct", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(WIDTH_IN, 5.40))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.100, right=0.980, top=0.945, bottom=0.085, wspace=0.33, hspace=0.33)
    axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]])

    ax = axes[0, 0]
    add_panel_label(ax, "A", x=-0.22, y=1.04)
    y_sp = np.arange(len(sp_list))
    bw = 0.19
    for fi, fm in enumerate(forms_a):
        vals = []
        for sp_k, _ in sp_list:
            sub = mp18[(mp18["Species_Group"] == sp_k) & (mp18["Form_Std"] == fm)]
            vals.append(sub["Real_USD"].sum() / sub["Weight_KG"].sum() if sub["Weight_KG"].sum() > 0 else 0.0)
        ax.barh(y_sp + (fi - 1.5) * bw, vals, height=bw, color=PROCESSING_COLORS[fm], edgecolor="#FFFFFF", lw=0.35, label=form_short[fm])
    ax.set_yticks(y_sp)
    ax.set_yticklabels([s[1] for s in sp_list], fontsize=6.5)
    ax.set_xlabel("Real FOB Unit Value, 2018–24 (2015 USD/kg)", fontweight="semibold", fontsize=7.2)
    ax.set_xlim(0, 11.4)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.7, borderpad=0.28)

    ax = axes[0, 1]
    add_panel_label(ax, "B", x=-0.20, y=1.04)
    ys = [sh_pct[c].values for c in form_stack_order]
    lbls_b = [c.replace("Prepared / Preserved / Canned", "Prepared/Canned").replace("Smoked / Cured / Dried / Salted", "Smoked/Cured").replace("Roes, Livers & Flours", "Roes & Flours") for c in form_stack_order]
    ax.stackplot(sh_pct.index, *ys, labels=lbls_b, colors=[PROCESSING_COLORS[c] for c in form_stack_order], alpha=0.88)
    ax.axvline(2001, color="#B91C1C", linestyle=":", lw=0.85)
    ax.text(2001.5, 93, "China WTO", fontsize=5.8, color="#B91C1C", fontweight="bold")
    ax.axvline(2020, color="#B91C1C", linestyle=":", lw=0.85)
    ax.text(2019.5, 93, "COVID", fontsize=5.8, color="#B91C1C", fontweight="bold", ha="right")
    ax.set_xlim(1995, 2024)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Year", fontweight="semibold", fontsize=7.2)
    ax.set_ylabel("Share of Real Export Value (%)", fontweight="semibold", fontsize=7.2)
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.3, columnspacing=0.6, borderpad=0.25)

    ax = axes[1, 0]
    add_panel_label(ax, "C", x=-0.22, y=1.04)
    ax.scatter(sp_uv["TL"], sp_uv["UV"], s=np.sqrt(sp_uv["V_bn"]) * 7 + 16, c=sp_uv["TL"], cmap="coolwarm", edgecolors="#1E293B", lw=0.5, alpha=0.88, zorder=4)
    m, b = np.polyfit(sp_uv["TL"], sp_uv["UV"], 1)
    xv = np.linspace(1.9, 4.6, 50)
    ax.plot(xv, m * xv + b, color="#B91C1C", linestyle="--", lw=1.0)
    c_ann = {
        "Live Aquaculture Fry & Ornamental": ("Live Edible Fish", (-8, 6), "right"),
        "Crabs, Lobsters & Other Crustaceans": ("Crabs & Lobsters", (9, -4), "left"),
        "Sea Cucumber, Urchins & Invertebrates": ("Sea Cucumber", (9, -11), "left"),
        "Shrimp & Prawns": ("Shrimp", (9, 7), "left"),
        "Atlantic & Pacific Salmon": ("Salmon", (-8, 11), "right"),
        "Bluefin Tuna & Major Tunas": ("Tunas", (-4, 15), "center"),
        "Herring, Sardines & Small Pelagics": ("Small Pelagics", (-10, 4), "right"),
        "Mussels, Oysters & Bivalves": ("Bivalves", (4, 24), "center"),
        "Cod, Hake, Pollock & Whitefish": ("Whitefish", (-8, -14), "right"),
    }
    for _, r in sp_uv[sp_uv["Species_Group"].isin(c_ann)].iterrows():
        nm, (dx, dy), ha = c_ann[r["Species_Group"]]
        ax.annotate(nm, xy=(r["TL"], r["UV"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=5.5, fontweight="bold", color="#0F172A", arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.45, shrinkB=2.5), zorder=6)
    ax.set_xlabel("Ecological Mean Trophic Level (TL)", fontweight="semibold", fontsize=7.2)
    ax.set_ylabel("Realized Real UV (2015 USD/kg)", fontweight="semibold", fontsize=7.2)
    ax.set_xlim(1.85, 4.78)
    ax.set_ylim(0.4, 15.6)

    ax = axes[1, 1]
    add_panel_label(ax, "D", x=-0.24, y=1.04)
    yd = np.arange(len(rent))
    cols_d = [OKABE_ITO["bluish_green"] if v >= 0 else OKABE_ITO["vermillion"] for v in rent["Spread_Pct"]]
    ax.barh(yd, rent["Spread_Pct"], color=cols_d, height=0.64, edgecolor="#FFFFFF", lw=0.4)
    ax.axvline(0, color="#1E293B", lw=0.75)
    for i, r in rent.iterrows():
        v = r["Spread_Pct"]
        txt = f"{v:+.1f}% ({r['UV_X']:.2f}/{r['UV_M']:.2f})"
        if v >= 0:
            ax.text(v + 3.5, i, txt, va="center", ha="left", fontsize=5.45, fontweight="semibold", color="#0F172A")
        else:
            ax.text(3.5, i, txt, va="center", ha="left", fontsize=5.45, fontweight="semibold", color="#B91C1C")
    ax.set_yticks(yd)
    ax.set_yticklabels(rent["Name"], fontsize=6.5)
    ax.set_xlim(-45, 240)
    ax.set_xlabel("Export-to-Import UV Spread (%)", fontweight="semibold", fontsize=7.2)

    save_one_earth_figure(fig, "Figure_S4", is_main=False)


def build_s5(ap: pd.DataFrame):
    set_cell_style()
    pr = pd.read_csv(_in("summary/network/pagerank_stability.csv", "outputs/v2/network/pagerank_stability.csv"))

    sub15 = ap[ap["Year"] >= 2015]
    exp_s = sub15.groupby("Exporter_ISO3")["Value_Real_USD"].sum() / 1e9
    imp_s = sub15.groupby("Importer_ISO3")["Value_Real_USD"].sum() / 1e9
    turn = exp_s.add(imp_s, fill_value=0.0).sort_values(ascending=False)
    top80 = turn.head(80).index.tolist()

    dy = sub15[sub15["Exporter_ISO3"].isin(top80) & sub15["Importer_ISO3"].isin(top80)].groupby(["Exporter_ISO3", "Importer_ISO3"])["Value_Real_USD"].sum().reset_index()
    idx_m = {iso: i for i, iso in enumerate(top80)}
    W = np.zeros((len(top80), len(top80)))
    for _, r in dy.iterrows():
        W[idx_m[r["Exporter_ISO3"]], idx_m[r["Importer_ISO3"]]] = r["Value_Real_USD"] / 1e9

    S = W + W.T
    evals, evecs = np.linalg.eigh(S)
    core = np.abs(evecs[:, np.argmax(evals)])
    core = core / core.max()

    U, _, Vt = np.linalg.svd(W, full_matrices=False)
    hub_pct = np.abs(U[:, 0])
    hub_pct = hub_pct / hub_pct.sum() * 100.0
    auth_pct = np.abs(Vt[0, :])
    auth_pct = auth_pct / auth_pct.sum() * 100.0

    rows = []
    for i, iso in enumerate(top80):
        xv, mv = exp_s.get(iso, 0.0), imp_s.get(iso, 0.0)
        tot = xv + mv
        nxr = (xv - mv) / tot if tot > 0 else 0.0
        c = core[i]
        if c >= 0.28:
            typ = "Processing Core" if abs(nxr) <= 0.25 else ("Harvest Core" if nxr > 0.25 else "Consumer Market Core")
        elif c >= 0.12:
            typ = "Semi-Periphery"
        else:
            typ = "Periphery"
        rows.append({"ISO3": iso, "Turnover": tot, "NXR": nxr, "Coreness": c, "Hub": hub_pct[i], "Auth": auth_pct[i], "Typology": typ})
    df_net = pd.DataFrame(rows)

    fig = plt.figure(figsize=(WIDTH_IN, 2.95))
    gs = gridspec.GridSpec(1, 3, figure=fig, left=0.075, right=0.920, top=0.895, bottom=0.175, wspace=0.52)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    add_panel_label(ax1, "A", x=-0.28, y=1.04)
    typ_colors = {
        "Processing Core": OKABE_ITO["vermillion"],
        "Harvest Core": OKABE_ITO["bluish_green"],
        "Consumer Market Core": OKABE_ITO["blue"],
        "Semi-Periphery": OKABE_ITO["orange"],
        "Periphery": OKABE_ITO["gray"],
    }
    for typ, col in typ_colors.items():
        sub = df_net[df_net["Typology"] == typ]
        ax1.scatter(sub["Turnover"], sub["Coreness"], s=np.clip(sub["Turnover"] * 0.42, 9, 100), color=col, alpha=0.84, edgecolors="#1E293B", lw=0.4)
    ann1 = {
        "USA": ((-9, 0), "right"), "CHN": ((-9, 6), "right"), "JPN": ((7, 4), "left"),
        "NOR": ((8, 3), "left"), "FRA": ((-5, -13), "center"), "ESP": ((9, 8), "left"),
        "VNM": ((7, 4), "left"), "CHL": ((10, -11), "left"),
        "IND": ((-6, 12), "right"), "RUS": ((8, 10), "left"),
    }
    for _, r in df_net[df_net["ISO3"].isin(ann1)].iterrows():
        (dx, dy), ha = ann1[r["ISO3"]]
        ax1.annotate(canon_country(r["ISO3"]).replace("United States", "USA"), xy=(r["Turnover"], r["Coreness"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=4.9, fontweight="bold", color="#0F172A", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.4, shrinkB=2))
    handles_a = [Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markeredgecolor="#1E293B", markersize=3.8, label=typ) for typ, col in typ_colors.items()]
    ax1.legend(handles=handles_a, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.5, borderpad=0.20, handletextpad=0.35)
    ax1.set_xlim(-14, 345)
    ax1.set_ylim(-0.06, 1.12)
    ax1.set_xlabel("Turnover, 2015–24 (USD bn)", fontweight="semibold", fontsize=6.6)
    ax1.set_ylabel("Borgatti–Everett Coreness", fontweight="semibold", fontsize=6.6)

    add_panel_label(ax2, "B", x=-0.28, y=1.04)
    sc = ax2.scatter(df_net["Auth"], df_net["Hub"], s=np.clip(df_net["Turnover"] * 0.40, 9, 98), c=df_net["NXR"], cmap="coolwarm", vmin=-1.0, vmax=1.0, alpha=0.88, edgecolors="#1E293B", lw=0.4)
    ann2 = {
        "CHN": ((-8, -4), "right"), "USA": ((-8, 6), "right"), "JPN": ((0, 9), "center"),
        "VNM": ((10, -3), "left"), "CHL": ((10, 10), "left"), "IND": ((12, -2), "left"),
        "NOR": ((10, 4), "left"), "ECU": ((11, 5), "left"), "RUS": ((11, -7), "left"),
    }
    for _, r in df_net[df_net["ISO3"].isin(ann2)].iterrows():
        (dx, dy), ha = ann2[r["ISO3"]]
        ax2.annotate(canon_country(r["ISO3"]).replace("United States", "USA"), xy=(r["Auth"], r["Hub"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=4.9, fontweight="bold", color="#0F172A", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.4, shrinkB=2))
    cb = fig.colorbar(sc, ax=ax2, fraction=0.055, pad=0.03)
    cb.set_label("NXR", fontsize=6.0, labelpad=2.0)
    cb.ax.tick_params(labelsize=5.4)
    ax2.set_xlabel("HITS Authority (% Demand)", fontweight="semibold", fontsize=6.6)
    ax2.set_ylabel("HITS Hub (% Supply)", fontweight="semibold", fontsize=6.6)

    add_panel_label(ax3, "C", x=-0.30, y=1.04)
    l1, = ax3.plot(pr["Year"], pr["n_edges"] / 1000.0, color=OKABE_ITO["blue"], lw=1.45, label="Corridors (k, left)")
    ax3.set_xlabel("Year", fontweight="semibold", fontsize=6.6)
    ax3.set_ylabel("Active Corridors (k)", fontweight="semibold", fontsize=6.6, color=OKABE_ITO["blue"])
    ax3.tick_params(axis="y", labelcolor=OKABE_ITO["blue"])
    ax3.set_ylim(0, 12.5)
    ax3.set_xlim(1994.8, 2024.5)

    ax3r = ax3.twinx()
    ax3r.spines["top"].set_visible(False)
    ax3r.spines["left"].set_visible(False)
    ax3r.grid(False)
    l2, = ax3r.plot(pr["Year"], pr["rho_alpha075"], color=OKABE_ITO["bluish_green"], lw=1.2, ls="--", label=r"Damping $\rho$ (right)")
    l3, = ax3r.plot(pr["Year"], pr["rho_vs_prev_year"], color=OKABE_ITO["vermillion"], lw=1.2, ls="-.", label=r"Yr-to-Yr $\rho$ (right)")
    ax3r.set_ylabel(r"Spearman $\rho$", fontweight="semibold", fontsize=6.6)
    ax3r.set_ylim(0.84, 1.01)
    ax3.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()], loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.7, borderpad=0.20)

    save_one_earth_figure(fig, "Figure_S5", is_main=False)


def build_s6(ap: pd.DataFrame, reg_map: pd.DataFrame):
    set_cell_style()
    tdf = pd.read_csv(ONE_EARTH_DATA_DIR / "trophic_transfer_summary.csv")
    agg = tdf[(tdf["Grouping_Type"] == "Regional_Bloc") & (tdf["Window"] == "1995-2024") & (tdf["Group_Name"] != "Other / Oceanic Territories")].copy()
    agg = agg.sort_values("Delta_MTL_Export_Minus_Import", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(WIDTH_IN, 3.25))
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.140, right=0.915, top=0.900, bottom=0.165, wspace=0.33)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    add_panel_label(ax1, "A", x=-0.34, y=1.04)
    cols_a = [OKABE_ITO["bluish_green"] if v >= 0 else OKABE_ITO["vermillion"] for v in agg["Delta_MTL_Export_Minus_Import"]]
    y1 = np.arange(len(agg))
    ax1.barh(y1, agg["Delta_MTL_Export_Minus_Import"], color=cols_a, height=0.60, edgecolor="#FFFFFF", lw=0.4, label="Net Wt (Wild TL)")
    ax1.scatter(agg["Delta_MTL_FeedAdj_Salmon28"], y1, marker="D", s=16, color="#0F172A", zorder=5, label="Feed-Adj. Salmon (TL=2.8)")
    ax1.scatter(agg["Delta_MTL_LWE_FeedAdj"], y1, marker="o", s=16, facecolors="#FFFFFF", edgecolors="#0F172A", lw=0.9, zorder=6, label="LWE + Feed-Adj.")
    ax1.axvline(0, color="#1E293B", lw=0.75)
    for i, r in agg.iterrows():
        v = r["Delta_MTL_Export_Minus_Import"]
        if v >= 0:
            ax1.text(max(v, r["Delta_MTL_FeedAdj_Salmon28"], r["Delta_MTL_LWE_FeedAdj"]) + 0.018, i, f"{v:+.3f}", va="center", ha="left", fontsize=5.7, fontweight="semibold")
        else:
            ax1.text(min(v, r["Delta_MTL_FeedAdj_Salmon28"], r["Delta_MTL_LWE_FeedAdj"]) - 0.018, i, f"{v:+.3f}", va="center", ha="right", fontsize=5.7, fontweight="semibold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([BLOC_SHORT.get(b, b) for b in agg["Group_Name"]], fontsize=6.4)
    ax1.set_xlim(-0.54, 0.38)
    ax1.set_xlabel(r"Trophic Spread ($\Delta$MTL = MTL$_X$ − MTL$_M$)", fontweight="semibold", fontsize=7.0)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.45, borderpad=0.18)

    add_panel_label(ax2, "B", x=-0.22, y=1.04)
    norm_div = mpl.colors.TwoSlopeNorm(vmin=-0.32, vcenter=0.0, vmax=0.14)
    sc = ax2.scatter(agg["MTL_Export"], agg["Net_Real_Balance_USD_bn"], s=(agg["Exp_Qty_Mt"] + agg["Imp_Qty_Mt"]) * 0.45 + 36, c=agg["Delta_MTL_Export_Minus_Import"], cmap="coolwarm", norm=norm_div, edgecolors="#1E293B", lw=0.55, alpha=0.92, zorder=4)
    ax2.axhline(0, color="#475569", linestyle="--", lw=0.75)
    offsets_b = {
        "Latin America & Caribbean": ((10, -4), "left"), "South Asia": ((8, 5), "left"),
        "Sub-Saharan Africa": ((0, 15), "center"), "Middle East & North Africa": ((-8, 9), "right"),
        "Eurasia & Post-Soviet": ((0, 14), "center"), "East Asia & Pacific": ((12, -8), "left"),
        "Europe (EU-27, EFTA & Other)": ((12, 4), "left"), "North America": ((12, -7), "left"),
    }
    for _, r in agg.iterrows():
        (dx, dy), ha = offsets_b.get(r["Group_Name"], ((8, 5), "left"))
        ax2.annotate(BLOC_SHORT.get(r["Group_Name"], r["Group_Name"]), xy=(r["MTL_Export"], r["Net_Real_Balance_USD_bn"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=5.7, fontweight="bold", arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.45))
    cb = fig.colorbar(sc, ax=ax2, fraction=0.052, pad=0.03)
    cb.set_label(r"$\Delta$MTL", fontsize=6.8, labelpad=2.0)
    cb.ax.tick_params(labelsize=6.0)
    ax2.set_xlim(3.20, 3.74)
    ax2.set_ylim(-340, 350)
    ax2.set_xlabel(r"Export Mean Trophic Level (MTL$_X$)", fontweight="semibold", fontsize=7.0)
    ax2.set_ylabel("Cum. Net Balance, 1995–24 (USD bn)", fontweight="semibold", fontsize=7.0)

    save_one_earth_figure(fig, "Figure_S6", is_main=False)


def build_s7():
    set_cell_style()
    mp = pd.read_parquet(_master_parquet(), columns=["Year", "Trade_Flow", "Reporter_ISO3", "Partner_ISO3", "Trade_Value_USD"])
    mp = mp[mp["Year"].between(2015, 2024)].copy()
    non_c = {"S19", "E19", "X1", "W00", "ALL", "EUR", "_X", "OAS", "XXX", "N/A", "_AC"}
    mp = mp[~mp["Reporter_ISO3"].isin(non_c) & ~mp["Partner_ISO3"].isin(non_c)].copy()

    exp = mp[mp["Trade_Flow"] == "Export"].groupby(["Reporter_ISO3", "Partner_ISO3"])["Trade_Value_USD"].sum().reset_index(name="FOB")
    imp = mp[mp["Trade_Flow"] == "Import"].groupby(["Partner_ISO3", "Reporter_ISO3"])["Trade_Value_USD"].sum().reset_index()
    imp.columns = ["Reporter_ISO3", "Partner_ISO3", "CIF"]
    mir = pd.merge(exp, imp, on=["Reporter_ISO3", "Partner_ISO3"], how="inner")
    mir["Mean_V"] = 0.5 * (mir["FOB"] + mir["CIF"])
    mir = mir[mir["Mean_V"] >= 100e6].copy()
    mir["Delta"] = np.abs(mir["FOB"] - mir["CIF"]) / mir["Mean_V"]
    mir["Ratio"] = mir["CIF"] / mir["FOB"]
    mir = mir.sort_values("Mean_V", ascending=False).head(15).copy()

    entrepot = {"HKG", "SGP", "NLD", "ARE", "PAN"}

    def _cls(r):
        if r["Delta"] <= 0.15 and 0.98 <= r["Ratio"] <= 1.16:
            return "Normal Logistics & CIF/FOB Wedge"
        if (r["Reporter_ISO3"] in entrepot or r["Partner_ISO3"] in entrepot) and r["Delta"] > 0.25:
            return "Entrepot Transshipment & Re-export Hub"
        if r["Ratio"] > 1.30:
            return "Exporter Customs Undervaluation"
        if r["Ratio"] < 0.75:
            return "Importer Tariff Evasion / Unreported Flow"
        if r["Delta"] > 0.30:
            return "High IUU / Discrepancy Signal"
        return "Moderate Valuation Discrepancy"

    mir["Class"] = mir.apply(_cls, axis=1)
    def _short_c(iso):
        return canon_country(iso).replace("United States", "USA").replace("United Kingdom", "UK").replace("South Korea", "S. Korea").replace("Netherlands", "NLD")
    mir["Corridor"] = [f"{_short_c(r['Reporter_ISO3'])} → {_short_c(r['Partner_ISO3'])}" for _, r in mir.iterrows()]
    mir = mir.iloc[::-1].reset_index(drop=True)
    cif_df = pd.read_csv(_in("summary/validation/empirical_cif_fob_ratios.csv", "outputs/v2/validation/empirical_cif_fob_ratios.csv"))

    fig = plt.figure(figsize=(WIDTH_IN, 3.60))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.08, 0.92], left=0.175, right=0.985, top=0.905, bottom=0.150, wspace=0.31)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    add_panel_label(ax1, "A", x=-0.54, y=1.04)
    col_map = {
        "Normal Logistics & CIF/FOB Wedge": OKABE_ITO["blue"],
        "Exporter Customs Undervaluation": OKABE_ITO["vermillion"],
        "Importer Tariff Evasion / Unreported Flow": OKABE_ITO["orange"],
        "High IUU / Discrepancy Signal": OKABE_ITO["vermillion"],
        "Moderate Valuation Discrepancy": OKABE_ITO["sky_blue"],
        "Entrepot Transshipment & Re-export Hub": OKABE_ITO["bluish_green"],
    }
    cols1 = [col_map.get(c, OKABE_ITO["gray"]) for c in mir["Class"]]
    y1 = np.arange(len(mir))
    ax1.barh(y1, mir["Delta"] * 100, color=cols1, height=0.64, edgecolor="#FFFFFF", lw=0.35)
    ax1.axvline(15, color="#94A3B8", ls=":", lw=0.75, label="Normal (≤15%)")
    ax1.axvline(30, color=OKABE_ITO["vermillion"], ls="--", lw=0.8, label="High (>30%)")
    for i, r in mir.iterrows():
        d = r["Delta"] * 100
        ax1.text(d + 2.5, i, f"{d:.1f}%", va="center", fontsize=5.2, color="#0F172A")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(mir["Corridor"], fontsize=5.6)
    ax1.set_xlim(0, 228)
    ax1.set_xlabel(r"Mirror Discrepancy $\delta_{ij}$ (%)", fontweight="semibold", fontsize=6.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.0, borderpad=0.22)

    add_panel_label(ax2, "B", x=-0.08, y=1.04)
    arch_short = {
        "Normal Logistics & CIF/FOB Wedge": "Normal CIF",
        "Moderate Valuation Discrepancy": "Moderate",
        "Exporter Customs Undervaluation": "Underval.",
        "Importer Tariff Evasion / Unreported Flow": "Unreported",
        "Entrepot Transshipment & Re-export Hub": "Entrepot",
        "High IUU / Discrepancy Signal": "High Discr.",
    }
    ax2.axvline(1.0, color="#64748B", lw=0.7)
    ax2.axvline(1.10, color=OKABE_ITO["blue"], ls=":", lw=0.8, label="CIF/FOB ~1.10")
    for i, r in mir.iterrows():
        v = r["Ratio"]
        v_plot = min(v, 3.0)
        is_out = v > 1.30 or v < 0.75
        ax2.barh(i, v_plot, height=0.64, color="#FED7AA" if is_out else "#BAE6FD", edgecolor=OKABE_ITO["vermillion"] if is_out else OKABE_ITO["blue"], lw=0.5)
        lbl = f"{v:.1f}x (Transit)" if v > 3.0 else f"{v:.2f}x | {arch_short.get(r['Class'], '')}"
        ax2.text(min(v_plot, 2.3) + 0.07 if v <= 3.0 else 1.15, i, lbl, va="center", fontsize=4.95, fontweight="bold" if is_out else "normal", color="#9A3412" if v > 3.0 else "#0F172A")
    ax2.set_yticks(y1)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 4.15)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel(r"Ratio ($M^{CIF}_{ji} / X^{FOB}_{ij}$)", fontweight="semibold", fontsize=6.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.0, borderpad=0.22)

    add_panel_label(ax3, "C", x=-0.30, y=1.04)
    sc_styles = [
        ("all pairs", "All Pairs", OKABE_ITO["blue"], -0.14),
        ("pairs FOB>=USD 1m", "Pairs >= $1M", OKABE_ITO["bluish_green"], 0.14),
        ("Russia as exporter", "RUS Exporter", OKABE_ITO["vermillion"], 0.0),
    ]
    for sc_name, lbl, col, dx in sc_styles:
        sub = cif_df[cif_df["scope"] == sc_name].sort_values("Year")
        yerr_lo = sub["median_pair_ratio"] - sub["p25"]
        yerr_hi = sub["p75"] - sub["median_pair_ratio"]
        ax3.errorbar(sub["Year"] + dx, sub["median_pair_ratio"], yerr=[yerr_lo, yerr_hi], fmt="o", color=col, ecolor=col, elinewidth=1.0, capsize=2.0, ms=3.1, label=lbl)
    ax3.axhline(1.0, color="#475569", ls="--", lw=0.75)
    ax3.set_xlim(2019.4, 2024.6)
    ax3.set_xticks([2020, 2021, 2022, 2023, 2024])
    ax3.set_ylim(0.4, 3.9)
    ax3.set_xlabel("Year", fontweight="semibold", fontsize=6.8)
    ax3.set_ylabel("Median CIF/FOB (IQR)", fontweight="semibold", fontsize=6.8)
    ax3.text(2021.15, 2.75, "RUS IQR\nto 9.1x", fontsize=5.2, color=OKABE_ITO["vermillion"], fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=4.9, borderpad=0.22)

    save_one_earth_figure(fig, "Figure_S7", is_main=False)


def build_s8():
    set_cell_style()
    hub_viit = pd.read_csv(ONE_EARTH_DATA_DIR / "hub_directional_viit_asymmetry.csv").sort_values("Net_Quality_Tilt_pp", ascending=True).reset_index(drop=True)

    mp = pd.read_parquet(_master_parquet(), columns=["Year", "Trade_Flow", "Reporter_ISO3", "Partner_ISO3", "HS6_Code", "Species_Group", "Processing_Form", "Trade_Value_USD", "Weight_KG"])
    mp = mp[(mp["Year"].between(2009, 2024)) & (mp["Trade_Flow"] == "Export") & (mp["Weight_KG"] > 0) & (~mp["HS6_Code"].astype(str).isin(NON_FOOD_HS_ALL))].copy()

    triangles = [
        ("Whitefish\n(RUS/USA→CHN→W)", "Cod, Hake, Pollock & Whitefish", ["RUS", "USA"], "CHN", "Frozen Whole Round", ["USA", "DEU", "GBR", "FRA"], "Frozen Fillet & Meat"),
        ("Atlantic Salmon\n(NOR→POL→EU)", "Atlantic & Pacific Salmon", ["NOR"], "POL", "Fresh / Chilled Whole Round", ["DEU", "FRA", "ITA", "GBR"], "Fresh / Chilled Fillet & Meat"),
        ("Oceanic Tuna\n(Pacific→THA→W)", "Bluefin Tuna & Major Tunas", ["TWN", "S19", "SYC", "FSM", "ESP", "MDV", "PHL", "IDN", "PNG"], "THA", "Frozen Whole Round", ["USA", "JPN", "AUS", "DEU", "GBR", "CAN"], "Prepared / Preserved / Canned"),
    ]
    tri_rows = []
    for lbl, sp_k, origs, hub, f1, sinks, f2 in triangles:
        for e_lbl, y0, y1 in [("2009–2019", 2009, 2019), ("2020–2024", 2020, 2024)]:
            sub = mp[mp["Year"].between(y0, y1) & (mp["Species_Group"] == sp_k)]
            l1 = sub[sub["Reporter_ISO3"].isin(origs) & (sub["Partner_ISO3"] == hub) & (sub["Processing_Form"] == f1)]
            l2 = sub[(sub["Reporter_ISO3"] == hub) & sub["Partner_ISO3"].isin(sinks) & (sub["Processing_Form"] == f2)]
            uv1 = l1["Trade_Value_USD"].sum() / l1["Weight_KG"].sum()
            uv2 = l2["Trade_Value_USD"].sum() / l2["Weight_KG"].sum()
            tri_rows.append({"Label": lbl, "Era": e_lbl, "Markup": (uv2 - uv1) / uv1 * 100.0})
    tri_df = pd.DataFrame(tri_rows)

    fig = plt.figure(figsize=(WIDTH_IN, 4.25))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.18, 0.92], left=0.185, right=0.985, top=0.885, bottom=0.125, wspace=0.52)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # Panel A: Genuine Country-Specific Directional VIIT Asymmetry (Annual HS6 BACI FOB)
    add_panel_label(ax1, "A", x=-0.46, y=1.07)
    y1 = np.arange(len(hub_viit))
    ax1.barh(y1, hub_viit["HIIT_Pct"], height=0.66, color=OKABE_ITO["sky_blue"], edgecolor="#FFFFFF", lw=0.35, label="HIIT (±15%)")
    ax1.barh(y1, hub_viit["VIIT_High_Pct"], left=hub_viit["HIIT_Pct"], height=0.66, color=OKABE_ITO["bluish_green"], edgecolor="#FFFFFF", lw=0.35, label="VIIT-High (>1.15)")
    ax1.barh(y1, hub_viit["VIIT_Low_Pct"], left=hub_viit["HIIT_Pct"] + hub_viit["VIIT_High_Pct"], height=0.66, color=OKABE_ITO["orange"], edgecolor="#FFFFFF", lw=0.35, label="VIIT-Low (<0.85)")
    ax1.axvline(50, color="#64748B", ls=":", lw=0.7)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([f"{canon_country(r['ISO3']).replace('United States','USA').replace('United Kingdom','UK')} (${r['Total_Overlap_Real_USD_B']:.1f}B)" for _, r in hub_viit.iterrows()], fontsize=5.55)
    for i, r in hub_viit.iterrows():
        tilt = r["Net_Quality_Tilt_pp"]
        clr = OKABE_ITO["bluish_green"] if tilt >= 0 else OKABE_ITO["vermillion"]
        ax1.text(102.0, i, f"{tilt:+.0f}pp", va="center", fontsize=5.15, fontweight="bold", color=clr)
    ax1.set_xlim(0, 126)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Matched Overlap (%; Hi−Lo Tilt right)", fontweight="semibold", fontsize=6.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=5.1, borderpad=0.20)

    add_panel_label(ax2, "B", x=-0.42, y=1.07)
    tri_labels = [t[0] for t in triangles][::-1]
    yt = np.arange(len(tri_labels))
    bw = 0.34
    e3_vals = [tri_df[(tri_df["Label"] == lbl) & (tri_df["Era"] == "2009–2019")]["Markup"].iloc[0] for lbl in tri_labels]
    e4_vals = [tri_df[(tri_df["Label"] == lbl) & (tri_df["Era"] == "2020–2024")]["Markup"].iloc[0] for lbl in tri_labels]
    b1 = ax2.barh(yt + bw / 2, e3_vals, height=bw, color=OKABE_ITO["blue"], label="2009–2019")
    b2 = ax2.barh(yt - bw / 2, e4_vals, height=bw, color=OKABE_ITO["vermillion"], label="2020–2024")
    for bar, v in zip(list(b1) + list(b2), e3_vals + e4_vals):
        ax2.text(v + 5, bar.get_y() + bar.get_height() / 2, f"+{v:.1f}%", va="center", fontsize=5.7, fontweight="bold")
    ax2.set_yticks(yt)
    ax2.set_yticklabels(tri_labels, fontsize=5.8)
    ax2.set_xlim(0, 415)
    ax2.set_xlabel("Processing Hub UV Markup (%)", fontweight="semibold", fontsize=6.7)
    ax2.legend(loc="center right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.7, borderpad=0.25)

    save_one_earth_figure(fig, "Figure_S8", is_main=False)


def build_s9(ap: pd.DataFrame):
    set_cell_style()
    t_wins = [
        ("Pre-Tariff\n(2015–17)", [2015, 2016, 2017]),
        ("Phase-In\n(2018–20)", [2018, 2019, 2020]),
        ("Post-Tariff\n(2021–24)", [2021, 2022, 2023, 2024]),
    ]
    rows_a = []
    for w_lbl, yrs in t_wins:
        sub = ap[ap["Year"].isin(yrs)]
        n = len(yrs)
        rows_a.append({
            "Window": w_lbl,
            "USA_to_CHN": sub[(sub["Exporter_ISO3"] == "USA") & (sub["Importer_ISO3"] == "CHN")]["Value_Real_USD"].sum() / 1e9 / n,
            "CHN_to_USA": sub[(sub["Exporter_ISO3"] == "CHN") & (sub["Importer_ISO3"] == "USA")]["Value_Real_USD"].sum() / 1e9 / n,
            "Asia_to_USA": sub[(sub["Exporter_ISO3"].isin(["VNM", "IND", "IDN"])) & (sub["Importer_ISO3"] == "USA")]["Value_Real_USD"].sum() / 1e9 / n,
        })
    dfa = pd.DataFrame(rows_a)

    s_wins = [
        ("Pre-Sanctions\n(2018–21)", [2018, 2019, 2020, 2021]),
        ("Sanctions Era\n(2022–24)", [2022, 2023, 2024]),
    ]
    eu27 = {"AUT","BEL","BGR","HRV","CYP","CZE","DNK","EST","FIN","FRA","DEU","GRC","HUN","IRL","ITA","LVA","LTU","LUX","MLT","NLD","POL","PRT","ROU","SVK","SVN","ESP","SWE"}
    rows_b = []
    for w_lbl, yrs in s_wins:
        sub = ap[(ap["Year"].isin(yrs)) & (ap["Exporter_ISO3"] == "RUS")]
        n = len(yrs)
        rows_b.append({
            "Window": w_lbl,
            "Sanctioning": sub[sub["Importer_ISO3"].isin(["USA", "GBR", "CAN"])]["Value_Real_USD"].sum() / 1e9 / n,
            "EU27": sub[sub["Importer_ISO3"].isin(eu27)]["Value_Real_USD"].sum() / 1e9 / n,
            "EastAsia": sub[sub["Importer_ISO3"].isin(["CHN", "KOR", "JPN"])]["Value_Real_USD"].sum() / 1e9 / n,
        })
    dfb = pd.DataFrame(rows_b)

    fig = plt.figure(figsize=(WIDTH_IN, 2.95))
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.085, right=0.985, top=0.900, bottom=0.180, wspace=0.26)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    add_panel_label(ax1, "A", x=-0.19, y=1.04)
    xa = np.arange(len(dfa))
    bw = 0.26
    ax1.bar(xa - bw, dfa["USA_to_CHN"], width=bw, color=OKABE_ITO["blue"], label=r"USA $\rightarrow$ CHN")
    ax1.bar(xa, dfa["CHN_to_USA"], width=bw, color=OKABE_ITO["vermillion"], label=r"CHN $\rightarrow$ USA")
    ax1.bar(xa + bw, dfa["Asia_to_USA"], width=bw, color=OKABE_ITO["bluish_green"], label="SE/S Asia (VNM/IND/IDN) → USA")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(dfa["Window"], fontsize=6.6)
    ax1.set_ylabel("Mean Annual Trade (2015 USD bn/yr)", fontweight="semibold", fontsize=7.0)
    ax1.set_ylim(0, 6.6)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.6, borderpad=0.25)

    add_panel_label(ax2, "B", x=-0.19, y=1.04)
    xb = np.arange(len(dfb))
    ax2.bar(xb - bw, dfb["Sanctioning"], width=bw, color=OKABE_ITO["vermillion"], label="Sanctioning (USA/GBR/CAN)")
    ax2.bar(xb, dfb["EU27"], width=bw, color=OKABE_ITO["blue"], label="EU-27 (Non-Embargoed)")
    ax2.bar(xb + bw, dfb["EastAsia"], width=bw, color=OKABE_ITO["orange"], label="East Asia (CHN/KOR/JPN)")
    for i, r in dfb.iterrows():
        ax2.text(i - bw, r["Sanctioning"] + 0.09, f"{r['Sanctioning']:.2f}", ha="center", fontsize=6.0, fontweight="bold")
        ax2.text(i, r["EU27"] + 0.09, f"{r['EU27']:.2f}", ha="center", fontsize=6.0, fontweight="bold")
        ax2.text(i + bw, r["EastAsia"] + 0.09, f"{r['EastAsia']:.2f}", ha="center", fontsize=6.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(dfb["Window"], fontsize=6.6)
    ax2.set_ylabel("Mean Russian Exports (2015 USD bn/yr)", fontweight="semibold", fontsize=7.0)
    ax2.set_ylim(0, 5.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.6, borderpad=0.25)

    save_one_earth_figure(fig, "Figure_S9", is_main=False)


def build_s10(ap: pd.DataFrame):
    set_cell_style()
    top10_sp = ap[ap["Year"] == 2023].groupby("Species_Group")["Value_Real_USD"].sum().nlargest(10).index.tolist()
    top10_sp = ap[ap["Species_Group"].isin(top10_sp) & (ap["Year"] == 2024)].groupby("Species_Group")["Value_Real_USD"].sum().sort_values(ascending=True).index.tolist()

    epochs = [
        ("Pre-WTO (1995–00)", 1995, 2000, OKABE_ITO["blue"]),
        ("WTO Boom (2001–08)", 2001, 2008, OKABE_ITO["bluish_green"]),
        ("Scale-Up (2009–19)", 2009, 2019, OKABE_ITO["orange"]),
        ("Polycrisis (2020–24)", 2020, 2024, OKABE_ITO["vermillion"]),
    ]

    rows = []
    for sp in top10_sp:
        sub = ap[ap["Species_Group"] == sp]
        yr_v = sub.groupby("Year")["Value_Real_USD"].sum()
        yr_q = sub[sub["Has_Qty"]].groupby("Year")["Quantity_t"].sum()
        r = {"Species_Group": sp}
        for e_lbl, y0, y1, _ in epochs:
            v0, v1 = yr_v.get(y0, np.nan), yr_v.get(y1, np.nan)
            r[e_lbl] = ((v1 / v0) ** (1.0 / (y1 - y0)) - 1.0) * 100.0 if (v0 > 0 and v1 > 0) else 0.0
        q0, q1 = yr_q.get(2020, np.nan), yr_q.get(2024, np.nan)
        q_cagr = ((q1 / q0) ** (1.0 / 4.0) - 1.0) * 100.0 if (q0 > 0 and q1 > 0) else 0.0
        r["Vol_CAGR_20_24"] = q_cagr
        r["UV_Spread"] = r["Polycrisis (2020–24)"] - q_cagr
        rows.append(r)
    df_c = pd.DataFrame(rows)

    short_s10 = [
        s.replace("Other Marine & Freshwater Finfish", "Other Finfish")
         .replace("Crabs, Lobsters & Other Crustaceans", "Crabs & Lobsters")
         .replace("Cod, Hake & Identified Whitefish (excl. HS92 uncoded pollock)", "Cod & Hake*")
         .replace("Cod, Hake & Identified Whitefish", "Cod & Hake*")
         .replace("Cod, Hake, Pollock & Whitefish", "Cod & Hake*")
         .replace("Herring, Sardines & Small Pelagics", "Small Pelagics")
         .replace("Squid, Cuttlefish & Octopus", "Cephalopods")
         .replace("Bluefin Tuna & Major Tunas", "Major Tunas")
         .replace("Atlantic & Pacific Salmon", "Salmon")
         .replace("Mussels, Oysters & Bivalves", "Bivalves")
         .replace("Sea Cucumber, Urchins & Invertebrates", "Sea Cucumber/Inv.")
         .replace("Mackerel & Horse Mackerel", "Mackerel")
        for s in df_c["Species_Group"]
    ]

    fig = plt.figure(figsize=(WIDTH_IN, 3.95))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.10, 1.02], left=0.205, right=0.985, top=0.880, bottom=0.135, wspace=0.14)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    y = np.arange(len(df_c))
    w = 0.19

    add_panel_label(ax1, "A", x=-0.46, y=1.06)
    for idx, (e_lbl, _, _, col) in enumerate(epochs):
        ax1.barh(y + (1.5 - idx) * w, df_c[e_lbl], height=w, color=col, edgecolor="#FFFFFF", lw=0.35, label=e_lbl)
    ax1.axvline(0, color="#1E293B", lw=0.75)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_s10, fontsize=6.4)
    ax1.set_xlabel("Real Value CAGR Across Eras (%)", fontweight="semibold", fontsize=7.1)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.4, borderpad=0.24)

    add_panel_label(ax2, "B", x=-0.06, y=1.06)
    ax2.barh(y + 0.18, df_c["Polycrisis (2020–24)"], height=0.34, color=OKABE_ITO["blue"], edgecolor="#FFFFFF", lw=0.35, label="Real Value CAGR")
    ax2.barh(y - 0.18, df_c["Vol_CAGR_20_24"], height=0.34, color=OKABE_ITO["gray"], edgecolor="#FFFFFF", lw=0.35, label="Volume CAGR")
    ax2.axvline(0, color="#1E293B", lw=0.75)
    for i, r in df_c.iterrows():
        x_txt = max(r["Polycrisis (2020–24)"], r["Vol_CAGR_20_24"], 0) + 0.45
        ax2.text(x_txt, i, rf"$\Delta$UV: {r['UV_Spread']:+.1f}%", va="center", ha="left", fontsize=5.7, fontweight="bold", color="#0F172A")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    lo_x = min(df_c["Vol_CAGR_20_24"].min(), df_c["Polycrisis (2020–24)"].min()) - 1.5
    hi_x = max(df_c["Vol_CAGR_20_24"].max(), df_c["Polycrisis (2020–24)"].max()) + 6.2
    ax2.set_xlim(lo_x, hi_x)
    ax2.set_xlabel("Polycrisis Growth, 2020–24 (%)", fontweight="semibold", fontsize=7.1)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.5, borderpad=0.22)

    save_one_earth_figure(fig, "Figure_S10", is_main=False)


def main():
    parser = argparse.ArgumentParser(description="Build Cell Press / One Earth Main (1-6) and SI (S1-S10) Figures.")
    parser.add_argument("--main", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6], help="Main figure numbers (1..6), pass --no-main to skip.")
    parser.add_argument("--no-main", action="store_true", help="Skip main figures.")
    parser.add_argument("--si", nargs="*", default=[f"S{i}" for i in range(1, 11)], help="SI tags (S1..S10), pass --no-si to skip.")
    parser.add_argument("--no-si", action="store_true", help="Skip SI figures.")
    args = parser.parse_args()

    if not args.no_main:
        builders = {
            1: build_figure_1,
            2: build_figure_2,
            3: build_figure_3,
            4: build_figure_4,
            5: build_figure_5,
            6: build_figure_6,
        }
        for num in args.main:
            builders[num]()

    if not args.no_si:
        tags = [t.upper() for t in args.si]
        need_ap = any(t in {"S1", "S2", "S4", "S5", "S6", "S9", "S10"} for t in tags)
        need_reg = any(t in {"S2", "S3", "S6"} for t in tags)
        ap = None
        if need_ap:
            ap = pd.read_parquet(
                _panel_parquet(),
                columns=["Year", "Exporter_ISO3", "Importer_ISO3", "HS92_Code", "Species_Group", "Processing_Form", "Value_USD", "Value_Real_USD", "Quantity_t", "Has_Qty"],
            )
            ap = ap[~ap["HS92_Code"].isin(NON_FOOD_HS92)].copy()
        reg = None
        if need_reg:
            reg = pd.read_csv(_in("config/country_region_mapping.csv"))[["ISO3", "Geopolitical_Bloc"]].drop_duplicates("ISO3")
            reg["ISO3"] = reg["ISO3"].astype(str).str.strip()
            reg["Bloc_Canon"] = reg["Geopolitical_Bloc"].map(map_bloc_canonical)

        si_dispatch = {
            "S1": lambda: build_s1(ap),
            "S2": lambda: build_s2(ap, reg),
            "S3": lambda: build_s3(reg),
            "S4": lambda: build_s4(ap),
            "S5": lambda: build_s5(ap),
            "S6": lambda: build_s6(ap, reg),
            "S7": build_s7,
            "S8": build_s8,
            "S9": lambda: build_s9(ap),
            "S10": lambda: build_s10(ap),
        }
        for tag in tags:
            si_dispatch[tag]()

    print("[Done] One Earth figures build complete.")


if __name__ == "__main__":
    main()
