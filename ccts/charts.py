"""Publication-style charts for the CCTS model, in the spirit of Stata's monochrome graphs.

Every chart function returns (figure, data) so the exact numbers behind a figure can be
exported alongside it. `export` writes PDF, SVG and PNG plus a CSV of the data, all
stamped with the scenario ID.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from matplotlib import font_manager  # noqa: E402

from .model import Market, Policy, Result  # noqa: E402

# Bundle the font so figures look the same on every machine (Liberation Sans is metric-compatible with Arial).
_FONT_DIR = Path(__file__).resolve().parent / "fonts"
for _f in _FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(_f))

# ----------------------------------------------------------------------- style
TEXT_WIDTH_IN = 6.5          # full text width of a journal page
DEFAULT_SIZE = (TEXT_WIDTH_IN, 4.0)

INK = "#000000"
GREY_DARK = "#4d4d4d"
GREY_MID = "#8c8c8c"
GREY_LIGHT = "#d9d9d9"
GRID = "#e6e6e6"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,          # embed TrueType so text stays editable in the PDF
    "svg.fonttype": "none",
}


def _fig(size=DEFAULT_SIZE):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=size)
    return fig, ax


def _note(fig, note: str | None):
    """Stata-style note under the x-axis title, aligned with the left edge of the figure."""
    if note:
        ax = fig.axes[0]
        ax.annotate(note, xy=(0.0, 0.0), xycoords=("figure fraction", ax.xaxis.label),
                    xytext=(0, -8), textcoords="offset points", ha="left", va="top",
                    fontsize=8, color=GREY_DARK, annotation_clip=False)


# ---------------------------------------------------------------- scenario ID
def scenario_id(firms: pd.DataFrame, techs: pd.DataFrame, policy: Policy) -> str:
    """Short hash of data and settings: identical inputs always give the same ID."""
    payload = json.dumps(
        {"firms": firms.to_csv(index=False), "techs": techs.to_csv(index=False), "policy": asdict(policy)},
        sort_keys=True, default=str,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------- charts
def market_curves(market: Market, result: Result, p_max: float | None = None, note: str | None = None):
    """Credit demand and supply against price, with the equilibrium marked."""
    p_max = p_max or max(1.25 * result.price, 1.1 * float(market.macs.max()))
    steps = market.macs[market.macs <= p_max]
    prices = np.unique(np.concatenate([np.linspace(0.0, p_max, 801), steps, np.maximum(steps - 1e-6, 0)]))
    data = market.curves(prices)
    with plt.rc_context(STYLE):
        fig, ax = _fig()
        ax.plot(data["demand"], data["price"], color=INK, label="Demand (buyers' shortfall)")
        ax.plot(data["supply"], data["price"], color=INK, linestyle=(0, (4, 2)), label="Supply (sellers' surplus)")
        q_star = result.totals["traded_volume"]
        ax.plot([q_star], [result.price], marker="o", color=INK, markersize=4, zorder=5)
        ax.plot([0, q_star], [result.price, result.price], color=GREY_MID, linewidth=0.8, linestyle=":")
        ax.plot([q_star, q_star], [0, result.price], color=GREY_MID, linewidth=0.8, linestyle=":")
        ax.annotate(f"${result.price:,.1f}", (q_star, result.price), xytext=(6, 6), textcoords="offset points",
                    fontsize=9)
        ax.set_xlabel("Carbon Credit Certificates (MtCO$_2$e)")
        ax.set_ylabel("Price (USD per tCO$_2$e)")
        ax.set_xlim(left=0)
        ax.set_ylim(0, p_max)
        ax.legend(loc="upper left", bbox_to_anchor=(0.04, 1.0))
        _note(fig, note)
    return fig, data


def macc_chart(market: Market, result: Result, sector: str, note: str | None = None):
    """Stepped marginal abatement cost curve for one sector, with the equilibrium price."""
    t = market.techs_in[market.techs_in["sector"] == sector].sort_values("mac").reset_index(drop=True)
    rows = (market.firms_in["sector"] == sector).to_numpy()
    q_total = market.q_actual0[rows].sum()
    t["potential"] = t["delta_e"] * q_total          # MtCO2e if output is in Mt
    t["left"] = t["potential"].cumsum() - t["potential"]
    at_price = np.isclose(t["mac"], result.price)
    t["adopted_share"] = np.where(at_price, result.partial_share, (t["mac"] < result.price).astype(float))
    y_top = max(t["mac"].max(), result.price) * 1.15
    with plt.rc_context(STYLE):
        fig, ax = _fig()
        for _, r in t.iterrows():
            w_in = r["potential"] * r["adopted_share"]
            if w_in > 0:
                ax.bar(r["left"], r["mac"], width=w_in, align="edge", color=GREY_MID, linewidth=0)
            if w_in < r["potential"]:
                ax.bar(r["left"] + w_in, r["mac"], width=r["potential"] - w_in, align="edge", color=GREY_LIGHT,
                       linewidth=0)
            ax.bar(r["left"], r["mac"], width=r["potential"], align="edge", fill=False, edgecolor=INK, linewidth=0.6)
            # Label inside the top of tall bars, just above short ones.
            inside = r["mac"] > 0.12 * y_top
            ax.annotate(r["tech"], (r["left"] + r["potential"] / 2, r["mac"]),
                        xytext=(0, -4 if inside else 3), textcoords="offset points",
                        ha="center", va="top" if inside else "bottom", fontsize=8)
        ax.axhline(result.price, color=INK, linestyle=(0, (4, 2)), linewidth=1.0)
        ax.annotate(f"Credit price ${result.price:,.1f}", (0, result.price), xytext=(4, 4),
                    textcoords="offset points", ha="left", va="bottom", fontsize=9)
        ax.set_xlabel(f"Abatement potential, sector {sector} (MtCO$_2$e)")
        ax.set_ylabel("Marginal abatement cost (USD per tCO$_2$e)")
        ax.set_xlim(0, t["potential"].sum() * 1.02)
        ax.set_ylim(0, y_top)
        _note(fig, note)
    data = t[["sector", "tech", "mac", "delta_e", "potential", "adopted_share"]]
    return fig, data


def net_positions(result: Result, note: str | None = None):
    """Each firm's net position: buyers above zero, sellers below."""
    d = result.firms[["firm_id", "sector", "net_position", "role"]].sort_values("net_position").reset_index(drop=True)
    with plt.rc_context(STYLE):
        fig, ax = _fig((TEXT_WIDTH_IN, max(2.5, 0.35 * len(d) + 1.0)))
        colours = [GREY_DARK if v > 0 else GREY_LIGHT for v in d["net_position"]]
        ax.barh(d["firm_id"], d["net_position"], color=colours, edgecolor=INK, linewidth=0.6, height=0.6)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Net position (MtCO$_2$e): buyers positive, sellers negative")
        ax.set_ylabel("")
        _note(fig, note)
    return fig, d


# ---------------------------------------------------------------------- export
def fig_bytes(fig, fmt: str) -> bytes:
    """Render a figure to bytes (pdf, svg or png) with the house style, for download buttons."""
    import io

    buf = io.BytesIO()
    kw = {"dpi": 300} if fmt == "png" else {}
    with plt.rc_context(STYLE):
        fig.savefig(buf, format=fmt, bbox_inches="tight", pad_inches=0.05, **kw)
    return buf.getvalue()


def export(fig, data: pd.DataFrame, outdir: str | Path, name: str, scenario: str) -> list[Path]:
    """Write PDF, SVG, 300 dpi PNG and the CSV behind the chart, stamped with the scenario ID."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / f"{name}_{scenario}"
    paths = []
    meta_pdf = {"Title": name, "Subject": f"CCTS model, scenario {scenario}"}
    with plt.rc_context(STYLE):
        fig.savefig(f"{stem}.pdf", metadata=meta_pdf, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(f"{stem}.svg", metadata={"Title": name, "Description": f"scenario {scenario}"},
                    bbox_inches="tight", pad_inches=0.05)
        fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    data.to_csv(f"{stem}.csv", index=False)
    for ext in ("pdf", "svg", "png", "csv"):
        paths.append(Path(f"{stem}.{ext}"))
    return paths
