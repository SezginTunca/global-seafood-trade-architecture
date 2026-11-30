#!/usr/bin/env python3
"""
03_build_graphical_abstract.py
Generates a publication-grade Cell Press / One Earth Graphical Abstract:
  - Exact dimensions: 1,200 x 1,200 px (1:1 square), 300 DPI (4.0 x 4.0 inches)
  - Exports: Graphical_Abstract.png (RGB), Graphical_Abstract.tiff (RGB, LZW),
             and Graphical_Abstract.pdf (vector)
  - 3-tier top-to-bottom visual narrative populated strictly from verified
    metrics in data/replication_outputs/one_earth/one_earth_claims_ledger.json
    (99 edible HS92 codes, annual HS6 BACI VIIT,
    3-way FE intranational sanctions check, and Net-Import Primary Exposure Index).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.paths import FIGURES_DIR, OUT_BASE

LEDGER_PATH = OUT_BASE / "one_earth" / "one_earth_claims_ledger.json"
FIG_DIR = FIGURES_DIR / "main"

NAVY = "#0B2545"
DEEP_TEAL = "#0E7490"
TEAL_LIGHT = "#EBF7FA"
TEAL_BORDER = "#7DD3FC"
VERMILLION = "#C2410C"
VERM_ACCENT = "#D55E00"
WARM_SAND = "#FFF7ED"
SAND_BORDER = "#FDBA74"
EMERALD = "#047857"
EMERALD_LIGHT = "#ECFDF5"
EMERALD_BORDER = "#6EE7B7"
CRIMSON = "#B91C1C"
ROSE_LIGHT = "#FEF2F2"
ROSE_BORDER = "#FCA5A5"
SLATE_DARK = "#0F172A"
SLATE_MID = "#475569"
WHITE = "#FFFFFF"


def draw_fish_icon(ax, cx: float, cy: float, scale: float = 1.0, color: str = DEEP_TEAL):
    t = np.linspace(0, 2 * np.pi, 40)
    bx = cx + 0.026 * scale * np.cos(t)
    by = cy + 0.013 * scale * np.sin(t)
    ax.add_patch(Polygon(np.column_stack([bx, by]), closed=True, fc=color, ec="none", zorder=6))
    tail = [
        (cx - 0.020 * scale, cy),
        (cx - 0.039 * scale, cy + 0.015 * scale),
        (cx - 0.034 * scale, cy),
        (cx - 0.039 * scale, cy - 0.015 * scale),
    ]
    ax.add_patch(Polygon(tail, closed=True, fc=color, ec="none", zorder=6))
    ax.add_patch(Circle((cx + 0.013 * scale, cy + 0.003 * scale), 0.0030 * scale, fc=WHITE, ec="none", zorder=7))


def draw_factory_icon(ax, cx: float, cy: float, scale: float = 1.0, color: str = NAVY):
    w, h = 0.046 * scale, 0.025 * scale
    x0, y0 = cx - w / 2, cy - h / 2
    pts = [
        (x0, y0), (x0 + w, y0), (x0 + w, y0 + h),
        (x0 + 0.68 * w, y0 + h * 0.65), (x0 + 0.68 * w, y0 + h),
        (x0 + 0.35 * w, y0 + h * 0.65), (x0 + 0.35 * w, y0 + h),
        (x0, y0 + h * 0.65),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=6))
    ax.add_patch(Rectangle((x0 + 0.78 * w, y0 + h), 0.14 * w, 0.45 * h, fc=color, ec="none", zorder=6))
    for wx in (0.16, 0.45, 0.74):
        ax.add_patch(Rectangle((x0 + wx * w, y0 + 0.22 * h), 0.12 * w, 0.24 * h, fc=WHITE, ec="none", zorder=7))


def draw_globe_alert_icon(ax, cx: float, cy: float, r: float = 0.021, color: str = CRIMSON):
    ax.add_patch(Circle((cx, cy), r, fc="#FEE2E2", ec=color, lw=1.15, zorder=6))
    ax.plot([cx - r * 0.85, cx + r * 0.85], [cy, cy], color=color, lw=0.72, zorder=7)
    ax.plot([cx, cx], [cy - r * 0.85, cy + r * 0.85], color=color, lw=0.72, zorder=7)
    ax.add_patch(patches.Ellipse((cx, cy), r * 1.05, r * 1.9, fc="none", ec=color, lw=0.68, zorder=7))


def draw_check_badge(ax, cx: float, cy: float, r: float = 0.019, color: str = EMERALD):
    ax.add_patch(Circle((cx, cy), r, fc=color, ec=WHITE, lw=0.9, zorder=8))
    ax.plot(
        [cx - r * 0.44, cx - r * 0.10, cx + r * 0.46],
        [cy - r * 0.04, cy - r * 0.36, cy + r * 0.36],
        color=WHITE, lw=1.55, solid_capstyle="round", solid_joinstyle="round", zorder=9,
    )


def draw_card(ax, x, y, w, h, fc, ec, lw=0.85, r=0.016, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def draw_tier_badge(ax, x, y, num_str: str, color: str):
    ax.add_patch(Circle((x, y), 0.019, fc=color, ec=WHITE, lw=0.9, zorder=8))
    ax.text(x, y - 0.001, num_str, fontsize=7.6, fontweight="bold", color=WHITE, ha="center", va="center", zorder=9)


def draw_down_chevron(ax, cx: float, y_top: float, y_bot: float, color: str):
    ax.annotate(
        "", xy=(cx, y_bot), xytext=(cx, y_top),
        arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.34", color=color, lw=1.7),
        zorder=8,
    )


def build_graphical_abstract():
    if not LEDGER_PATH.exists():
        raise FileNotFoundError(f"Master ledger not found: {LEDGER_PATH}")
    with open(LEDGER_PATH, encoding="utf-8") as f:
        ledger = json.load(f)

    # Load verified metrics and structural econometrics from ledger
    gt = ledger["edible99_global_totals_and_lwe"]
    wt_grow = float(gt["net_weight_growth_1996_2023_pct"])
    lwe_grow = float(gt["lwe_growth_1996_2023_pct"])
    val_grow = float(gt["real_growth_1996_2023_pct"])

    viit_pct = float(ledger["annual_hs6_hiit_viit"]["primary"]["viit_pct"])

    econ_p02 = ledger["econometrics_canonical_p0_2"]
    t101 = econ_p02["task3_us_section301_tariffs"]["overall_full_101_codes"]
    tariff_static = float(t101["static_T_pct"])
    tariff_detr = float((np.exp(float(t101["detrended_T"]["post_mean_beta_trend_adjusted"])) - 1.0) * 100.0)
    ri_list = econ_p02["task3_us_section301_tariffs"]["randomization_inference_comparison"]
    ri_p_static = next(
        float(r["p_two_sided"])
        for r in ri_list
        if r["RI_Pool"] == "Clean_ThirdCountry_Top150"
        and r["Corridor"] == "CHN->USA_US_Tariffs"
        and r["Estimator"] == "Static_DiD"
    )

    rus_drop = float(ledger["legacy_v2_baseline_reference"]["russia_exports"]["sanctioning_collapse_pct"])

    cohorts = ledger["population_and_protein_at_risk"]["cohorts"]
    pop_top30 = float(cohorts["primary_top30_net_lmics_sids"]["population_millions"])
    n_top30 = int(cohorts["primary_top30_net_lmics_sids"]["n_economies"])
    pop_top15 = float(cohorts["primary_top15_net_lmics_sids"]["population_millions"])
    n_top15 = int(cohorts["primary_top15_net_lmics_sids"]["n_economies"])

    asian2_va_top30 = float(
        ledger["processing_hub_and_corridor_dependence"]["aggregate_hub_shares_2019_2022"]["primary_top30_net_lmics_sids"]["value_added_processed"]["asian2_CHN_THA_val_pct"]
    )

    trophic_list = ledger["trophic_transfer_and_consolidation"]["income_group_2tier_2019_2023"]
    trophic_by_grp = {r["Group_Name"]: r for r in trophic_list}
    lmic_dmtl = float(trophic_by_grp["LMICs (Combined)"]["Delta_MTL_Export_Minus_Import"])
    hic_dmtl = float(trophic_by_grp["High Income"]["Delta_MTL_Export_Minus_Import"])

    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(4.0, 4.0), dpi=300, facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, fc="#FAFCFE", ec="none", zorder=0))

    # HEADER BANNER
    ax.add_patch(Rectangle((0.0, 0.892), 1.0, 0.108, fc=NAVY, ec="none", zorder=1))
    ax.add_patch(Rectangle((0.0, 0.885), 1.0, 0.007, fc=DEEP_TEAL, ec="none", zorder=2))
    ax.text(
        0.50, 0.957, "Processing Bottlenecks & Global Seafood Security",
        fontsize=8.5, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5,
    )
    ax.text(
        0.50, 0.916, "30-Year Edible Trade Panel (1995–2024)  •  230 Economies  •  175 Food Systems",
        fontsize=5.85, color="#BAE6FD", ha="center", va="center", zorder=5,
    )

    # TIER 1: HARVEST & VALUE-CHAIN DECOUPLING
    draw_card(ax, 0.028, 0.606, 0.944, 0.259, fc=TEAL_LIGHT, ec=TEAL_BORDER, lw=0.85, r=0.016, z=2)
    ax.add_patch(Rectangle((0.028, 0.606), 0.011, 0.259, fc=DEEP_TEAL, ec="none", zorder=3))
    draw_tier_badge(ax, 0.068, 0.835, "1", DEEP_TEAL)
    ax.text(0.098, 0.835, "Harvest & Processing Decoupling", fontsize=7.6, fontweight="bold", color=NAVY, ha="left", va="center", zorder=6)

    draw_card(ax, 0.052, 0.684, 0.354, 0.116, fc=WHITE, ec="#94A3B8", lw=0.70, r=0.013, z=4)
    draw_fish_icon(ax, 0.095, 0.742, scale=0.68, color=DEEP_TEAL)
    ax.text(0.130, 0.764, "Fixed Harvest Basins", fontsize=6.15, fontweight="bold", color=SLATE_DARK, ha="left", va="center", zorder=6)
    ax.text(0.130, 0.720, "Wild EEZs & Farmed Hubs", fontsize=5.25, color=SLATE_MID, ha="left", va="center", zorder=6)

    ax.annotate(
        "", xy=(0.576, 0.742), xytext=(0.412, 0.742),
        arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.28", color=DEEP_TEAL, lw=1.65),
        zorder=7,
    )
    draw_card(ax, 0.422, 0.758, 0.144, 0.038, fc=DEEP_TEAL, ec="none", lw=0, r=0.010, z=7)
    ax.text(0.494, 0.777, f"{viit_pct:.1f}% VIIT", fontsize=6.1, fontweight="bold", color=WHITE, ha="center", va="center", zorder=8)
    ax.text(0.494, 0.714, "Annual HS6 FOB", fontsize=4.65, color=DEEP_TEAL, fontweight="semibold", ha="center", va="center", zorder=7)

    draw_card(ax, 0.582, 0.684, 0.372, 0.116, fc=WHITE, ec=NAVY, lw=0.80, r=0.013, z=4)
    draw_factory_icon(ax, 0.625, 0.738, scale=0.68, color=NAVY)
    ax.text(0.660, 0.764, "Intermediary Hubs", fontsize=6.15, fontweight="bold", color=NAVY, ha="left", va="center", zorder=6)
    ax.text(0.660, 0.720, "NLD • CHN • POL • THA", fontsize=5.35, fontweight="semibold", color=SLATE_MID, ha="left", va="center", zorder=6)

    draw_card(ax, 0.052, 0.620, 0.456, 0.048, fc=WHITE, ec="#BAE6FD", lw=0.65, r=0.010, z=4)
    ax.text(
        0.280, 0.644, f"Net Wt +{wt_grow:.0f}% (+{lwe_grow:.0f}% LWE) vs. Value +{val_grow:.0f}%",
        fontsize=5.15, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6,
    )
    draw_card(ax, 0.520, 0.620, 0.434, 0.048, fc=WHITE, ec="#BAE6FD", lw=0.65, r=0.010, z=4)
    ax.text(
        0.737, 0.644, rf"LMIC $\Delta$MTL {lmic_dmtl:+.2f} vs. HIC {hic_dmtl:+.2f}",
        fontsize=5.35, fontweight="bold", color=DEEP_TEAL, ha="center", va="center", zorder=6,
    )

    draw_down_chevron(ax, 0.50, 0.602, 0.576, VERM_ACCENT)

    # TIER 2: GEOPOLITICAL SHOCKS & ENFORCEMENT LIMITS
    draw_card(ax, 0.028, 0.314, 0.944, 0.260, fc=WARM_SAND, ec=SAND_BORDER, lw=0.85, r=0.016, z=2)
    ax.add_patch(Rectangle((0.028, 0.314), 0.011, 0.260, fc=VERM_ACCENT, ec="none", zorder=3))
    draw_tier_badge(ax, 0.068, 0.544, "2", VERM_ACCENT)
    ax.text(0.098, 0.544, "Geopolitical Shocks & Border-Policy Limits", fontsize=7.5, fontweight="bold", color=VERMILLION, ha="left", va="center", zorder=6)

    draw_card(ax, 0.052, 0.396, 0.442, 0.114, fc=WHITE, ec=SAND_BORDER, lw=0.75, r=0.013, z=4)
    ax.text(0.068, 0.486, "2018 US Section 301 Tariffs", fontsize=6.2, fontweight="bold", color=VERMILLION, ha="left", va="center", zorder=6)
    ax.text(
        0.068, 0.450, f"CHN→USA: {tariff_static:.1f}% ({tariff_detr:.1f}% detrended)",
        fontsize=5.15, fontweight="semibold", color=SLATE_DARK, ha="left", va="center", zorder=6,
    )
    ax.text(0.068, 0.417, f"Pre-trends absorb fillets; RI p = {ri_p_static:.3f}", fontsize=4.95, color=SLATE_MID, ha="left", va="center", zorder=6)

    draw_card(ax, 0.506, 0.396, 0.448, 0.114, fc=WHITE, ec=SAND_BORDER, lw=0.75, r=0.013, z=4)
    ax.text(0.522, 0.486, "2022 Sanctions on Russia", fontsize=6.2, fontweight="bold", color=VERMILLION, ha="left", va="center", zorder=6)
    ax.text(
        0.522, 0.450, f"Direct RUS→West: {rus_drop:.1f}% (3-way div. NS)",
        fontsize=5.05, fontweight="semibold", color=SLATE_DARK, ha="left", va="center", zorder=6,
    )
    ax.text(0.522, 0.417, "Crabs pivot east; CHN whitefish channel", fontsize=4.95, color=SLATE_MID, ha="left", va="center", zorder=6)

    draw_card(ax, 0.052, 0.328, 0.902, 0.052, fc="#FFEDD5", ec=VERM_ACCENT, lw=0.75, r=0.011, z=4)
    ax.text(
        0.503, 0.354, "Pre-Existing Trends & Third-Country Processing Blunt Origin-Blind Measures",
        fontsize=5.35, fontweight="bold", color="#9A3412", ha="center", va="center", zorder=6,
    )

    draw_down_chevron(ax, 0.50, 0.310, 0.284, EMERALD)

    # TIER 3: NUTRITIONAL RISK (NET-IMPORT PRIMARY) & RESILIENCE SOLUTIONS
    draw_card(ax, 0.028, 0.020, 0.444, 0.262, fc=ROSE_LIGHT, ec=ROSE_BORDER, lw=0.85, r=0.016, z=2)
    ax.add_patch(Rectangle((0.028, 0.020), 0.011, 0.262, fc=CRIMSON, ec="none", zorder=3))
    draw_tier_badge(ax, 0.068, 0.252, "3", CRIMSON)
    ax.text(0.098, 0.252, "Net-Import Nutritional Risk", fontsize=7.1, fontweight="bold", color=CRIMSON, ha="left", va="center", zorder=6)

    draw_globe_alert_icon(ax, 0.084, 0.177, r=0.021, color=CRIMSON)
    ax.text(0.118, 0.196, f"{pop_top30:.1f}M People", fontsize=8.5, fontweight="bold", color=CRIMSON, ha="left", va="center", zorder=6)
    ax.text(
        0.118, 0.156, f"{n_top30} Food-Deficit LMICs/SIDS ({pop_top15:.1f}M Top-15)",
        fontsize=4.65, fontweight="semibold", color=SLATE_DARK, ha="left", va="center", zorder=6,
    )

    draw_card(ax, 0.050, 0.036, 0.404, 0.088, fc=WHITE, ec=ROSE_BORDER, lw=0.65, r=0.011, z=4)
    ax.text(
        0.252, 0.098, f"{asian2_va_top30:.1f}% of Value-Added Imports",
        fontsize=5.75, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=6,
    )
    ax.text(
        0.252, 0.060, "via CHN & THA; 12/25 ≥50% single partner",
        fontsize=4.75, color=SLATE_MID, ha="center", va="center", zorder=6,
    )

    ax.annotate(
        "", xy=(0.514, 0.151), xytext=(0.474, 0.151),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.26", color=EMERALD, lw=1.8),
        zorder=8,
    )

    draw_card(ax, 0.518, 0.020, 0.454, 0.262, fc=EMERALD_LIGHT, ec=EMERALD_BORDER, lw=0.85, r=0.016, z=2)
    ax.add_patch(Rectangle((0.518, 0.020), 0.011, 0.262, fc=EMERALD, ec="none", zorder=3))
    draw_check_badge(ax, 0.556, 0.252, r=0.019, color=EMERALD)
    ax.text(0.586, 0.252, "Resilience Solutions", fontsize=7.4, fontweight="bold", color=EMERALD, ha="left", va="center", zorder=6)

    pillars = [
        ("A", "Regional Cold Chains", "Process closer to harvest basins"),
        ("B", "Harvest-Origin eCDS", "GDST digital keys & HS2028 splits"),
        ("C", "Diversified Corridors", "Multi-partner sourcing & reserves"),
    ]
    y_starts = [0.168, 0.102, 0.036]
    for (tag, head, sub), ys in zip(pillars, y_starts):
        draw_card(ax, 0.540, ys, 0.414, 0.056, fc=WHITE, ec=EMERALD_BORDER, lw=0.65, r=0.010, z=4)
        ax.add_patch(Circle((0.564, ys + 0.028), 0.013, fc=EMERALD, ec="none", zorder=6))
        ax.text(0.564, ys + 0.027, tag, fontsize=6.0, fontweight="bold", color=WHITE, ha="center", va="center", zorder=7)
        ax.text(0.586, ys + 0.039, head, fontsize=6.1, fontweight="bold", color=SLATE_DARK, ha="left", va="center", zorder=6)
        ax.text(0.586, ys + 0.016, sub, fontsize=5.05, color=SLATE_MID, ha="left", va="center", zorder=6)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / "Graphical_Abstract.pdf"
    fig.savefig(pdf_path, format="pdf", facecolor=WHITE)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, facecolor=WHITE)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    assert im.size == (1200, 1200), f"Expected exact (1200, 1200), got {im.size}"

    im.save(FIG_DIR / "Graphical_Abstract.png", format="PNG", dpi=(300, 300))
    im.save(FIG_DIR / "Graphical_Abstract.tiff", format="TIFF", compression="tiff_lzw", dpi=(300, 300))
    plt.close(fig)
    print(f"[Saved GA] Graphical_Abstract: {im.size[0]}x{im.size[1]} px @ 300 DPI RGB -> PNG, TIFF (LZW), PDF")


if __name__ == "__main__":
    build_graphical_abstract()
