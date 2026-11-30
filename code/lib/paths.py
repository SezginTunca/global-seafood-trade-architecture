"""
paths.py — Portable repository path resolution keeping all datasets external.

Datasets (raw, derived, config, summary outputs, tables, and figure source data)
are NEVER stored inside `repository/`. Instead they resolve against:
  1. `$SEAFOOD_DATA_ROOT` (if set in environment)
  2. `<workspace_root>/data` (when running inside the local project workspace)
  3. `REPO_ROOT/data` (gitignored fallback for external clones)

All newly generated replication outputs are written under `<DATA_HOME>/replication_outputs/`.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
FIGURES_DIR = REPO_ROOT / "figures"

WORKSPACE_ROOT: Path | None = (
    REPO_ROOT.parents[1]
    if (len(REPO_ROOT.parents) >= 2 and (REPO_ROOT.parents[1] / "data").is_dir())
    else None
)

_env_data_root = os.environ.get("SEAFOOD_DATA_ROOT", "").strip()
if _env_data_root:
    DATA_HOME = Path(_env_data_root).expanduser().resolve()
elif WORKSPACE_ROOT is not None:
    DATA_HOME = WORKSPACE_ROOT / "data"
else:
    DATA_HOME = REPO_ROOT / "data"

OUT_BASE = DATA_HOME / "replication_outputs"
OUT_CONFIG_DIR = OUT_BASE / "config"
OUT_DERIVED_DIR = OUT_BASE / "derived"
OUT_SUMMARY_DIR = OUT_BASE / "summary"
OUT_TABLES_DIR = OUT_BASE / "tables"
OUT_SOURCE_DATA_DIR = OUT_BASE / "source_data"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_input(*rel_candidates: str | Path, description: str = "") -> Path:
    """Locate a dataset or config file strictly outside repository/ (or gitignored fallback)."""
    roots: list[Path] = [OUT_BASE, DATA_HOME]
    if WORKSPACE_ROOT is not None:
        roots.append(WORKSPACE_ROOT)
    fallback_data = REPO_ROOT / "data"
    if fallback_data not in roots:
        roots.append(fallback_data)

    checked: list[str] = []
    for root in roots:
        for cand in rel_candidates:
            p = root / cand
            checked.append(str(p))
            if p.exists():
                return p

    label = description or ", ".join(str(c) for c in rel_candidates)
    raise FileNotFoundError(
        f"Required dataset not found ({label}). Checked:\n  - "
        + "\n  - ".join(checked)
        + "\nSet SEAFOOD_DATA_ROOT to the directory containing your datasets."
    )
