#!/usr/bin/env python3
"""
01_build_hs92_taxonomy.py
Explicit, auditable HS1992 concordance for BACI HS92: 101 six-digit HS92 codes
mapped onto 15 commercial species groups and 7 post-harvest processing forms.

Output: data/config/hs92_species_taxonomy.csv
Validation: every HS92 code in headings 0301-0307, 1604, 1605 present in the
BACI product file must be mapped (exits non-zero if any in-scope code is missing).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lib.paths import OUT_CONFIG_DIR, ensure_dir, resolve_input

OUT = OUT_CONFIG_DIR / "hs92_species_taxonomy.csv"

SAL = "Atlantic & Pacific Salmon"
TRO = "Rainbow & Freshwater Trout"
FLA = "Flatfish & Turbot"
TUN = "Bluefin Tuna & Major Tunas"
PEL = "Herring, Sardines & Small Pelagics"
COD = "Cod, Hake, Pollock & Whitefish"
MAC = "Mackerel & Horse Mackerel"
BAS = "European Seabass"
OTH = "Other Marine & Freshwater Finfish"
SHR = "Shrimp & Prawns"
CRA = "Crabs, Lobsters & Other Crustaceans"
BIV = "Mussels, Oysters & Bivalves"
CEP = "Squid, Cuttlefish & Octopus"
INV = "Sea Cucumber, Urchins & Invertebrates"
LIV = "Live Aquaculture Fry & Ornamental"

LIVE = "Live"
FRESH = "Fresh / Chilled"
FROZ = "Frozen"
FIL = "Fillet & Meat"
CURED = "Smoked / Cured / Dried / Salted"
PREP = "Prepared / Preserved / Canned"
BYP = "Roes, Livers & Flours"

# (HS92 code): (species_group, processing_form, note)
MAP = {
    # 0301 live fish
    "030110": (LIV, LIVE, "ornamental"),
    "030191": (TRO, LIVE, ""),
    "030192": (OTH, LIVE, "eels"),
    "030193": (OTH, LIVE, "carp"),
    "030199": (OTH, LIVE, "other live fish"),
    # 0302 fresh/chilled whole
    "030211": (TRO, FRESH, ""),
    "030212": (SAL, FRESH, ""),
    "030219": (SAL, FRESH, "other salmonidae"),
    "030221": (FLA, FRESH, "halibut"),
    "030222": (FLA, FRESH, "plaice"),
    "030223": (FLA, FRESH, "sole"),
    "030229": (FLA, FRESH, ""),
    "030231": (TUN, FRESH, "albacore"),
    "030232": (TUN, FRESH, "yellowfin"),
    "030233": (TUN, FRESH, "skipjack"),
    "030239": (TUN, FRESH, ""),
    "030240": (PEL, FRESH, "herring"),
    "030250": (COD, FRESH, "cod"),
    "030261": (PEL, FRESH, "sardines/sprats"),
    "030262": (COD, FRESH, "haddock"),
    "030263": (COD, FRESH, "coalfish"),
    "030264": (MAC, FRESH, ""),
    "030265": (OTH, FRESH, "dogfish/sharks"),
    "030266": (OTH, FRESH, "eels"),
    "030269": (OTH, FRESH, "other fish"),
    "030270": (OTH, BYP, "livers & roes"),
    # 0303 frozen whole
    "030310": (SAL, FROZ, "Pacific salmon"),
    "030321": (TRO, FROZ, ""),
    "030322": (SAL, FROZ, "Atlantic/Danube salmon"),
    "030329": (SAL, FROZ, "other salmonidae"),
    "030331": (FLA, FROZ, "halibut"),
    "030332": (FLA, FROZ, "plaice"),
    "030333": (FLA, FROZ, "sole"),
    "030339": (FLA, FROZ, ""),
    "030341": (TUN, FROZ, "albacore"),
    "030342": (TUN, FROZ, "yellowfin"),
    "030343": (TUN, FROZ, "skipjack"),
    "030349": (TUN, FROZ, ""),
    "030350": (PEL, FROZ, "herring"),
    "030360": (COD, FROZ, "cod"),
    "030371": (PEL, FROZ, "sardines/sprats"),
    "030372": (COD, FROZ, "haddock"),
    "030373": (COD, FROZ, "coalfish"),
    "030374": (MAC, FROZ, ""),
    "030375": (OTH, FROZ, "dogfish/sharks"),
    "030376": (OTH, FROZ, "eels"),
    "030377": (BAS, FROZ, "sea bass (Dicentrarchus spp.)"),
    "030378": (COD, FROZ, "hake"),
    "030379": (OTH, FROZ, "other fish"),
    "030380": (OTH, BYP, "livers & roes"),
    # 0304 fillets and other fish meat (HS92: no species split)
    "030410": (OTH, FIL, "fresh/chilled, all species"),
    "030420": (OTH, FIL, "frozen fillets, all species"),
    "030490": (OTH, FIL, "other fish meat, all species"),
    # 0305 dried/salted/smoked
    "030510": (OTH, BYP, "flours/meals for human consumption"),
    "030520": (OTH, BYP, "livers & roes, cured"),
    "030530": (OTH, CURED, "fillets dried/salted"),
    "030541": (SAL, CURED, "smoked salmon"),
    "030542": (PEL, CURED, "smoked herring"),
    "030549": (OTH, CURED, "other smoked"),
    "030551": (COD, CURED, "dried cod"),
    "030559": (OTH, CURED, "other dried"),
    "030561": (PEL, CURED, "salted herring"),
    "030562": (COD, CURED, "salted cod"),
    "030563": (PEL, CURED, "salted anchovies"),
    "030569": (OTH, CURED, "other salted"),
    # 0306 crustaceans
    "030611": (CRA, FROZ, "rock lobster"),
    "030612": (CRA, FROZ, "lobster"),
    "030613": (SHR, FROZ, ""),
    "030614": (CRA, FROZ, "crabs"),
    "030619": (CRA, FROZ, "other crustaceans"),
    "030621": (CRA, FRESH, "rock lobster, not frozen"),
    "030622": (CRA, FRESH, "lobster, not frozen"),
    "030623": (SHR, FRESH, "not frozen"),
    "030624": (CRA, FRESH, "crabs, not frozen"),
    "030629": (CRA, FRESH, "other, not frozen"),
    # 0307 molluscs & aquatic invertebrates
    "030710": (BIV, FRESH, "oysters (all forms)"),
    "030721": (BIV, FRESH, "scallops live/fresh"),
    "030729": (BIV, FROZ, "scallops, frozen/dried/salted"),
    "030731": (BIV, FRESH, "mussels live/fresh"),
    "030739": (BIV, FROZ, "mussels, frozen/dried/salted"),
    "030741": (CEP, FRESH, "cuttlefish/squid live/fresh"),
    "030749": (CEP, FROZ, "cuttlefish/squid, frozen/dried/salted"),
    "030751": (CEP, FRESH, "octopus live/fresh"),
    "030759": (CEP, FROZ, "octopus, frozen/dried/salted"),
    "030760": (INV, FRESH, "snails (all forms)"),
    "030791": (INV, FRESH, "other molluscs/invertebrates live/fresh"),
    "030799": (INV, FROZ, "other molluscs/invertebrates, frozen/dried/salted"),
    # 1604 prepared fish
    "160411": (SAL, PREP, ""),
    "160412": (PEL, PREP, "herring"),
    "160413": (PEL, PREP, "sardines/sprats"),
    "160414": (TUN, PREP, "tunas/skipjack/bonito"),
    "160415": (MAC, PREP, ""),
    "160416": (PEL, PREP, "anchovies"),
    "160419": (OTH, PREP, "other fish, whole/pieces"),
    "160420": (OTH, PREP, "other prepared fish"),
    "160430": (OTH, PREP, "caviar and substitutes"),
    # 1605 prepared crustaceans & molluscs
    "160510": (CRA, PREP, "crab"),
    "160520": (SHR, PREP, ""),
    "160530": (CRA, PREP, "lobster"),
    "160540": (CRA, PREP, "other crustaceans"),
    "160590": (INV, PREP, "molluscs & other invertebrates"),
}


def main():
    ensure_dir(OUT.parent)
    df = pd.DataFrame(
        [(k, *v) for k, v in MAP.items()],
        columns=["HS92_Code", "Species_Group", "Processing_Form", "Note"],
    )
    df["Chapter"] = df["HS92_Code"].str[:2]

    prod_files = []
    try:
        baci_dir = resolve_input(
            "raw/baci", "external/baci", "data/raw/baci", "data/external/baci",
            description="CEPII BACI directory",
        )
        prod_files = sorted(glob.glob(str(baci_dir / "**" / "product_codes_HS92_*.csv"), recursive=True))
    except FileNotFoundError:
        pass

    status = 0
    if prod_files:
        p = pd.read_csv(prod_files[0], dtype=str)
        code_col = [c for c in p.columns if c.lower() in ("code", "k")][0]
        p[code_col] = p[code_col].str.zfill(6)
        scope = p[p[code_col].str[:4].isin([f"030{i}" for i in range(1, 8)] + ["1604", "1605"])]
        missing = sorted(set(scope[code_col]) - set(df["HS92_Code"]))
        extra = sorted(set(df["HS92_Code"]) - set(scope[code_col]))
        desc_col = [c for c in p.columns if "desc" in c.lower()][0]
        df = df.merge(
            scope[[code_col, desc_col]].rename(columns={code_col: "HS92_Code", desc_col: "BACI_Description"}),
            on="HS92_Code",
            how="left",
        )
        print(
            f"BACI HS92 in-scope codes: {len(scope)} | mapped: {len(df)} "
            f"| missing: {missing} | not in BACI: {extra}"
        )
        if missing:
            status = 1
    else:
        print("[!] BACI product_codes_HS92_*.csv not found; writing taxonomy without BACI validation.")

    df.to_csv(OUT, index=False)
    print(f"Saved {OUT} ({len(df)} codes, {df['Species_Group'].nunique()} species groups, {df['Processing_Form'].nunique()} forms)")
    sys.exit(status)


if __name__ == "__main__":
    main()
