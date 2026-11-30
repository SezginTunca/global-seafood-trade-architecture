#!/usr/bin/env python3
"""
run_replication.py — Verification & Replication Runner for One Earth (Cell Press):
"Processing bottlenecks reshape geopolitical trade shocks and threaten aquatic food security"

No datasets are stored inside `repository/`. External datasets resolve via `$SEAFOOD_DATA_ROOT`
or `<workspace_root>/data`, and generated outputs write strictly under
`<DATA_HOME>/replication_outputs/one_earth/`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CODE_DIR = REPO_ROOT / "code"
FIG_MAIN_DIR = REPO_ROOT / "figures" / "main"
FIG_SI_DIR = REPO_ROOT / "figures" / "supplementary"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lib.paths import DATA_HOME, OUT_BASE

FORBIDDEN_DATA_EXTS = {".csv", ".parquet", ".geojson", ".xlsx", ".xls", ".feather", ".tsv"}


def print_banner(text: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80)


def check_zero_datasets() -> None:
    print_banner("1. Verifying Zero Datasets Inside repository/")
    leaked = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in FORBIDDEN_DATA_EXTS
    ]
    if leaked:
        print(f"  [FAIL] Found dataset file(s) inside repository/: {leaked}", file=sys.stderr)
        sys.exit(1)
    print("  [OK] Zero dataset files present inside repository/.")


def check_dependencies() -> None:
    print_banner("2. Checking Python Dependencies")
    required = [
        "numpy", "pandas", "pyarrow", "scipy", "matplotlib",
        "PIL", "pyfixest", "networkx", "duckdb", "geopandas",
        "pyproj", "shapely", "openpyxl",
    ]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            missing.append(pkg)
            print(f"  [FAIL] {pkg} (missing)")
    if missing:
        print("\n[!] Install missing dependencies with: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)
    print("  All required dependencies verified.")


def check_figures() -> None:
    print_banner("3. Verifying Rendered Publication Figures")
    expected_main = [
        f"{stem}{ext}"
        for stem in ["Graphical_Abstract", "Figure_1", "Figure_2", "Figure_3", "Figure_4", "Figure_5", "Figure_6"]
        for ext in [".png", ".tiff", ".pdf"]
    ]
    expected_si = [
        f"Figure_S{i}{ext}"
        for i in range(1, 11)
        for ext in [".png", ".pdf"]
    ]
    missing = [f"main/{f}" for f in expected_main if not (FIG_MAIN_DIR / f).exists()]
    missing += [f"supplementary/{f}" for f in expected_si if not (FIG_SI_DIR / f).exists()]
    if missing:
        print(f"  [FAIL] Missing figure asset(s): {missing}", file=sys.stderr)
        sys.exit(1)
    print(f"  [OK] Verified {len(expected_main)} main figure assets and {len(expected_si)} SI figure assets.")


def check_external_ledgers() -> None:
    print_banner("4. Checking External Replication Ledgers (If Present)")
    oe_dir = OUT_BASE / "one_earth"
    claims_p = oe_dir / "one_earth_claims_ledger.json"
    econ_p = oe_dir / "econometrics" / "one_earth_econometrics_ledger.json"
    if not (claims_p.exists() and econ_p.exists()):
        print(f"  [SKIP] External ledger files not found under {oe_dir}.")
        print("         Set SEAFOOD_DATA_ROOT and run code/05..06 when replicating from raw open archives.")
        return

    claims = json.loads(claims_p.read_text(encoding="utf-8"))
    econ = json.loads(econ_p.read_text(encoding="utf-8"))
    viit = claims["annual_hs6_hiit_viit"]["primary"]["viit_pct"]
    pop30 = claims["population_and_protein_at_risk"]["cohorts"]["primary_top30_net_lmics_sids"]["population_millions"]
    static_b = econ["task3_us_section301_tariffs"]["overall_full_101_codes"]["static_T_post"]
    detr_b = econ["task3_us_section301_tariffs"]["overall_full_101_codes"]["detrended_T"]["post_mean_beta_trend_adjusted"]
    assert abs(viit - 77.45) < 0.05, f"Unexpected VIIT: {viit}"
    assert abs(pop30 - 239.78) < 0.1, f"Unexpected Top-30 Pop: {pop30}"
    assert abs(static_b - (-0.8086)) < 1e-3, f"Unexpected static tariff beta: {static_b}"
    assert abs(detr_b - (-0.4548)) < 1e-3, f"Unexpected detrended tariff beta: {detr_b}"
    print(f"  [OK] External ledgers verified (VIIT={viit}%, Top30_Pop={pop30}M, Tariff static={static_b:.4f}, detrended={detr_b:.4f}).")


def run_step(script_name: str, label: str) -> None:
    print_banner(label)
    res = subprocess.run([sys.executable, str(CODE_DIR / script_name)], cwd=REPO_ROOT, check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and optionally replicate One Earth empirical assets.")
    parser.add_argument("--run-econometrics", action="store_true", help="Re-run 06_one_earth_econometrics.py against external data.")
    parser.add_argument("--run-metrics", action="store_true", help="Re-run 05_one_earth_metrics.py against external data.")
    parser.add_argument("--rebuild-figures", action="store_true", help="Regenerate Figures 1-6, S1-S10, and Graphical Abstract.")
    args = parser.parse_args()

    print_banner("ONE EARTH REPLICATION VERIFIER\nProcessing Bottlenecks Reshape Geopolitical Trade Shocks & Threaten Aquatic Food Security")
    print(f"  External DATA_HOME : {DATA_HOME}")
    print(f"  External OUT_BASE  : {OUT_BASE}")

    check_zero_datasets()
    check_dependencies()
    check_figures()

    if args.run_econometrics:
        run_step("06_one_earth_econometrics.py", "Running 06_one_earth_econometrics.py")
    if args.run_metrics:
        run_step("05_one_earth_metrics.py", "Running 05_one_earth_metrics.py")
    if args.rebuild_figures:
        run_step("07_build_one_earth_figures.py", "Regenerating Main & SI Figures")
        run_step("08_build_graphical_abstract.py", "Regenerating Graphical Abstract")

    check_external_ledgers()
    print_banner("VERIFICATION COMPLETE")
    print("  Repository passed all asset, dependency, and zero-dataset checks.\n")


if __name__ == "__main__":
    main()
