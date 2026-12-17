"""Loading, checking and completing firm and technology tables.

Uploads may be CSV or Excel. The checks return plain-language messages: errors stop
the run, warnings are shown but the model still solves.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

FIRM_REQUIRED = ["firm_id", "sector", "q0", "e_b", "e_t"]
FIRM_OPTIONAL = ["p_y", "elasticity", "margin"]
TECH_REQUIRED = ["sector", "tech", "mac"]   # plus one of delta_e or potential

DEFAULTS = {"p_y": 100.0, "elasticity": 0.5, "margin": 0.10}

TOY_DIR = Path(__file__).resolve().parents[1] / "data" / "toy"


def load_toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(TOY_DIR / "firms.csv"), pd.read_csv(TOY_DIR / "techs.csv")


def read_table(uploaded) -> pd.DataFrame:
    """Read a Streamlit upload (or any file-like with .name) as CSV or Excel."""
    name = getattr(uploaded, "name", "").lower()
    data = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
    else:
        df = pd.read_csv(io.BytesIO(data))
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def sector_defaults(firms: pd.DataFrame) -> pd.DataFrame:
    """One row per sector with the default assumptions, seeded from firm values where present."""
    rows = []
    for s, g in firms.groupby("sector", sort=True):
        row = {"sector": s}
        for col, default in DEFAULTS.items():
            if col in g.columns and g[col].notna().any():
                row[col] = float(g[col].mean())
            else:
                row[col] = default
        rows.append(row)
    return pd.DataFrame(rows)


def complete_firms(firms: pd.DataFrame, defaults: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fill missing optional firm values from sector defaults; report what was filled."""
    f = firms.copy()
    notes = []
    d = defaults.set_index("sector")
    for col in FIRM_OPTIONAL:
        if col not in f.columns:
            f[col] = pd.NA
        missing = f[col].isna()
        if missing.any():
            f.loc[missing, col] = f.loc[missing, "sector"].map(d[col])
            notes.append(f"{col}: sector default used for {int(missing.sum())} of {len(f)} firms")
        f[col] = f[col].astype(float)
    return f, notes


def complete_techs(techs: pd.DataFrame, firms: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert abatement potential (MtCO2e) to intensity cuts per unit of output if needed."""
    t = techs.copy()
    notes = []
    if "delta_e" not in t.columns:
        t["delta_e"] = pd.NA
    if "potential" in t.columns:
        q_by_sector = firms.groupby("sector")["q0"].sum()
        need = t["delta_e"].isna() & t["potential"].notna()
        t.loc[need, "delta_e"] = t.loc[need, "potential"] / t.loc[need, "sector"].map(q_by_sector)
        if need.any():
            notes.append(f"delta_e computed from abatement potential and sector output for {int(need.sum())} technologies")
    t["delta_e"] = t["delta_e"].astype(float)
    return t[["sector", "tech", "mac", "delta_e"]], notes


def check(firms: pd.DataFrame, techs: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) in plain language."""
    errors, warnings = [], []

    miss = [c for c in FIRM_REQUIRED if c not in firms.columns]
    if miss:
        errors.append(f"Firm table is missing required columns: {', '.join(miss)}.")
    miss = [c for c in TECH_REQUIRED if c not in techs.columns]
    if miss:
        errors.append(f"Technology table is missing required columns: {', '.join(miss)}.")
    if "delta_e" not in techs.columns and "potential" not in techs.columns:
        errors.append("Technology table needs either a delta_e column (cut per unit of output) "
                      "or a potential column (MtCO2e).")
    if errors:
        return errors, warnings

    num = ["q0", "e_b", "e_t"]
    for c in num:
        bad = pd.to_numeric(firms[c], errors="coerce").isna()
        if bad.any():
            errors.append(f"Column {c} has missing or non-numeric values for: "
                          f"{', '.join(map(str, firms.loc[bad, 'firm_id'].head(5)))}.")
    if pd.to_numeric(techs["mac"], errors="coerce").isna().any():
        errors.append("Column mac has missing or non-numeric values.")
    if errors:
        return errors, warnings

    dup = firms["firm_id"][firms["firm_id"].duplicated()]
    if len(dup):
        errors.append(f"Duplicate firm IDs: {', '.join(map(str, dup.unique()[:5]))}.")
    above = firms["e_t"] > firms["e_b"]
    if above.any():
        errors.append(f"Target intensity is above baseline for: {', '.join(map(str, firms.loc[above, 'firm_id'].head(5)))}.")
    if (firms["q0"] <= 0).any():
        errors.append("Some firms have zero or negative baseline output.")
    no_macc = sorted(set(firms["sector"]) - set(techs["sector"]))
    if no_macc:
        errors.append(f"No technologies for sector(s): {', '.join(map(str, no_macc))}.")

    if (firms["e_b"] > 20).any():
        warnings.append("Some baseline intensities exceed 20 tCO2e per unit. Check the units "
                        "(kg instead of tonnes?).")
    if (techs["mac"] < 0).any():
        warnings.append("Some technologies have negative MACs. They will be adopted at any price.")
    orphan = sorted(set(techs["sector"]) - set(firms["sector"]))
    if orphan:
        warnings.append(f"Technologies for sector(s) with no firms are ignored: {', '.join(map(str, orphan))}.")
    return errors, warnings


def sector_reach(firms: pd.DataFrame, techs: pd.DataFrame) -> list[str]:
    """Warn where a sector's full MACC cannot meet its own required cut (absolute rule)."""
    msgs = []
    full = techs.groupby("sector")["delta_e"].sum()
    for s, g in firms.groupby("sector"):
        req = ((g["e_b"] - g["e_t"]) * g["q0"]).sum() / g["q0"].sum()
        if s in full and full[s] < req:
            msgs.append(f"Sector {s}: its whole MACC ({full[s]:.3f}) is smaller than its average required "
                        f"cut ({req:.3f}). It will be a net buyer at any price.")
    return msgs


def to_latex(df: pd.DataFrame, caption: str = "", label: str = "", digits: int = 3) -> str:
    """Booktabs table without extra dependencies."""
    def fmt(v):
        if isinstance(v, float):
            return f"{v:,.{digits}f}".replace(",", "{,}")
        return str(v).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")

    cols = [str(c).replace("_", " ") for c in df.columns]
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines += [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(fmt(v) for v in row.tolist()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)
