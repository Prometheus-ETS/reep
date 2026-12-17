"""CCTS Model Lab: a Streamlit front end for the REEP paper's stylised market model."""

from __future__ import annotations

import json
from dataclasses import asdict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ccts import charts
from ccts import data_io as dio
from ccts.model import Market, Policy

st.set_page_config(page_title="CCTS Model Lab", layout="wide")

CHART_WIDTH = 580  # pixels on screen; exports keep full journal size

STATUS_TEXT = {
    "cleared": "Market clears.",
    "floor_binding": "Price floor binds.",
    "ceiling_binding": "Price ceiling binds.",
    "zero_price": "Market is long at a zero price.",
    "no_equilibrium": "No equilibrium within the search range: the full MACC cannot close the gap.",
}

FIRM_LABELS = {
    "firm_id": "Firm", "sector": "Sector", "role": "Position",
    "q_baseline": "Baseline output", "q": "Output",
    "e_b": "Baseline GEI", "e_t": "Target GEI",
    "intensity": "Achieved GEI", "emissions": "Emissions",
    "permitted": "Permitted emissions", "net_position": "Net position (MtCO2e)",
}
PROFIT_LABELS = {
    "firm_id": "Firm", "sector": "Sector", "profit_baseline": "Baseline profit",
    "output_effect": "Output effect", "technology_effect": "Abatement cost",
    "carbon_market_effect": "Carbon market effect", "profit_change": "Change in profit",
}
ROLE_WORDS = {"buyer": "Buyer", "seller": "Seller", "balanced": "Balanced"}

# ================================================================= header
st.title("CCTS Model Lab")
st.markdown("**Subham Shrivastava**")
st.caption("Stylised partial-equilibrium model of India's Carbon Credit Trading Scheme, for the REEP paper.")
summary = st.container()

# =============================================================== sidebar: data
st.sidebar.header("Data")
source = st.sidebar.radio("Dataset", ["Toy economy (4 firms)", "Upload firm-level data"])
toy_firms, toy_techs = dio.load_toy()

if source.startswith("Toy"):
    firms_raw, techs_raw, data_label = toy_firms, toy_techs, "Toy economy"
else:
    st.sidebar.caption("File layout: see the Data specification tab.")
    f_up = st.sidebar.file_uploader("Firm table (CSV or Excel)", type=["csv", "xlsx", "xls"])
    t_up = st.sidebar.file_uploader("Technology table (CSV or Excel)", type=["csv", "xlsx", "xls"])
    firms_raw = techs_raw = None
    if f_up and t_up:
        firms_raw, techs_raw = dio.read_table(f_up), dio.read_table(t_up)
        data_label = f"Uploaded data ({f_up.name}, {t_up.name})"

# ========================================================== sidebar: policy
st.sidebar.header("Policy")
mode_label = st.sidebar.radio(
    "Instrument",
    ["Intensity standard (CCTS)", "Absolute cap"],
    help="Intensity standard: baseline-and-credit, permitted emissions = target GEI x actual output. "
         "Absolute cap: allocation fixed on forecast output.")
mode = "intensity" if mode_label.startswith("Intensity") else "cap"
stringency = st.sidebar.slider(
    "Target stringency (1 = targets as given)", 0.0, 3.0, 1.0, 0.05,
    help="Scales each entity's required GEI reduction (baseline GEI minus target GEI).")

shock_kind = st.sidebar.radio("Output shock", ["Uniform", "By sector"], horizontal=True)
output_shock = {}
sectors_for_shock = sorted((firms_raw if firms_raw is not None else toy_firms)["sector"].unique())
if shock_kind == "Uniform":
    pct = st.sidebar.slider("Output relative to forecast (%)", -30, 30, 0, 1)
    output_shock = {"all": 1 + pct / 100}
else:
    for s in sectors_for_shock:
        pct = st.sidebar.slider(f"{s}: output relative to forecast (%)", -30, 30, 0, 1, key=f"shock_{s}")
        output_shock[s] = 1 + pct / 100

use_floor = st.sidebar.checkbox("Price floor")
floor = st.sidebar.number_input("Floor (USD/tCO2e)", 0.0, value=10.0, step=1.0) if use_floor else 0.0
use_ceiling = st.sidebar.checkbox("Price ceiling")
ceiling = st.sidebar.number_input("Ceiling (USD/tCO2e)", 0.0, value=100.0, step=1.0) if use_ceiling else 0.0

st.sidebar.header("Model settings")
macc_rule = st.sidebar.radio(
    "Sector MACC applied to firms",
    ["absolute", "proportional"],
    format_func=lambda r: {"absolute": "Uniform GEI reduction per technology",
                           "proportional": "Scaled to firm baseline GEI"}[r])
elasticity_on = st.sidebar.toggle(
    "Output response (supply elasticity)", value=True,
    help="Off fixes output at baseline (elasticity zero).")

st.sidebar.header("Export")
note_in_exports = st.sidebar.checkbox("Source note on exported figures", value=False)

# =================================================================== tabs
tab_market, tab_macc, tab_firms, tab_tables, tab_assump, tab_guide, tab_scen = st.tabs(
    ["Market", "MACCs", "Net positions", "Tables", "Assumptions", "Data specification", "Scenario"])

# --------------------------------------------------------- data guide (always)
with tab_guide:
    st.subheader("Upload specification")
    for rule in dio.UPLOAD_RULES:
        st.markdown(f"- {rule}")
    st.markdown("**Type** distinguishes observed data from modelling assumptions.")
    st.markdown("#### Firm table")
    st.dataframe(dio.FIRM_GUIDE, hide_index=True)
    st.markdown("#### Technology table (MACC)")
    st.dataframe(dio.TECH_GUIDE, hide_index=True)
    st.markdown("#### Templates")
    st.caption("Templates contain the toy economy.")
    g1, g2 = st.columns(2)
    g1.download_button("Firm table template (CSV)", toy_firms.to_csv(index=False), "firms_template.csv",
                       "text/csv", on_click="ignore")
    g2.download_button("Technology table template (CSV)", toy_techs.to_csv(index=False), "techs_template.csv",
                       "text/csv", on_click="ignore")

if firms_raw is None:
    with summary:
        st.info("Upload a firm table and a technology table, or select the toy economy. "
                "Required layout: Data specification tab.")
    st.stop()

errors, warnings = dio.check(firms_raw, techs_raw)
if errors:
    with summary:
        st.error("Data check failed:\n\n" + "\n".join(f"- {e}" for e in errors)
                 + "\n\nSee the Data specification tab.")
    st.stop()

# ------------------------------------------------------------ assumptions
with tab_assump:
    st.subheader("Default parameters by sector")
    st.caption("Applied only where the firm table omits these columns or leaves them empty. Editable.")
    defaults = st.data_editor(
        dio.sector_defaults(firms_raw), hide_index=True, disabled=["sector"], key=f"defaults_{data_label}",
        column_config={
            "sector": st.column_config.TextColumn("Sector"),
            "p_y": st.column_config.NumberColumn("Product price (USD/unit)", min_value=0.0),
            "elasticity": st.column_config.NumberColumn("Supply elasticity", min_value=0.0),
            "margin": st.column_config.NumberColumn("Profit margin", min_value=0.0, max_value=1.0),
        },
    )

firms, fill_notes = dio.complete_firms(firms_raw, defaults)
techs, tech_notes = dio.complete_techs(techs_raw, firms)
warnings += dio.sector_reach(firms, techs)

with tab_assump:
    if fill_notes or tech_notes:
        st.markdown("**Defaults applied in this run:**")
        for n in fill_notes + tech_notes:
            st.markdown(f"- {n}")
    else:
        st.markdown("The firm table supplies all three parameters; defaults are not used.")
    st.subheader("Model assumptions")
    st.markdown("""
- Baseline-and-credit: entities below target GEI are issued CCCs equal to (target GEI minus achieved GEI) x output;
  entities above target surrender the difference. Cap mode allocates on forecast output instead.
- Firms adopt every technology with MAC at or below the CCC price. When the price sits on a MAC step, the marginal
  technology is partially adopted so that the market clears.
- Constant-elasticity supply response to the change in unit cost (net carbon cost plus abatement cost).
- Price-taking in product markets with fixed product prices, so no cost pass-through. Output responses, particularly
  under the cap, should be read as upper bounds.
- Static, single compliance period: no banking or borrowing.
- Competitive, frictionless CCC market: no transaction costs, no market power.
- Profit change uses a constant baseline unit margin, so the output effect is an upper bound on the loss.
""")

if use_floor and use_ceiling and floor > ceiling:
    with summary:
        st.error("The minimum price is above the maximum price.")
    st.stop()

policy = Policy(mode=mode, stringency=stringency, output_shock=output_shock,
                price_floor=floor if use_floor else None, price_ceiling=ceiling if use_ceiling else None,
                elasticity_on=elasticity_on, macc_rule=macc_rule)

# ================================================================== solve
market = Market(firms, techs, policy)
result = market.solve()
sid = charts.scenario_id(firms, techs, policy)
short_mode = "Intensity standard" if mode == "intensity" else "Absolute cap"
note = f"{data_label.split(' (')[0]}. {short_mode}. Scenario {sid}."

# ============================================================== summary
t = result.totals
with summary:
    m = st.columns(6)
    m[0].metric("CCC price", f"${result.price:,.2f}", help="USD per tCO2e")
    m[1].metric("Traded volume", f"{t['traded_volume']:,.3f} Mt")
    m[2].metric("Buyers / sellers", f"{t['n_buyers']} / {t['n_sellers']}")
    m[3].metric("Covered emissions", f"{t['emissions']:,.2f} Mt",
                delta=f"{t['emissions'] - t['baseline_emissions']:+,.2f} Mt vs BAU", delta_color="inverse")
    m[4].metric("Permitted emissions", f"{t['permitted']:,.2f} Mt")
    m[5].metric("Output change", f"{t['output_change_pct']:+.2f}%")

    msg = STATUS_TEXT[result.status]
    if result.status == "floor_binding":
        msg += f" Excess supply of {-result.imbalance:,.3f} MtCO2e at the floor (volume to withdraw)."
    elif result.status in ("ceiling_binding", "no_equilibrium"):
        msg += f" Excess demand of {result.imbalance:,.3f} MtCO2e."
    if result.status == "cleared" and 0 < result.partial_share < 1:
        msg += (f" Marginal technology (MAC ${result.price:,.2f}) partially adopted: "
                f"{100 * result.partial_share:.1f}%.")
    (st.success if result.status == "cleared" else st.warning)(msg)
    if warnings:
        with st.expander(f"Data warnings ({len(warnings)})"):
            for w in warnings:
                st.warning(w)


# ================================================================ helpers
def chart_block(name: str, build, explain: str):
    """Show a chart at screen size and offer PDF, SVG, PNG and CSV downloads at journal size."""
    st.caption(explain)
    fig, data = build(note)
    st.image(charts.fig_bytes(fig, "png"), width=CHART_WIDTH)
    plt.close(fig)
    fig_x, _ = build(note if note_in_exports else None)
    stem = f"{name}_{sid}"
    cols = st.columns([1, 1, 1, 1.4, 3])
    for col, fmt, mime in zip(cols[:3], ["pdf", "svg", "png"], ["application/pdf", "image/svg+xml", "image/png"]):
        col.download_button(fmt.upper(), charts.fig_bytes(fig_x, fmt), f"{stem}.{fmt}", mime,
                            key=f"{stem}_{fmt}", on_click="ignore")
    cols[3].download_button("Data (CSV)", data.to_csv(index=False), f"{stem}.csv", "text/csv",
                            key=f"{stem}_csv", on_click="ignore")
    plt.close(fig_x)


def table_block(name: str, df: pd.DataFrame, caption: str):
    st.dataframe(df, hide_index=True)
    c = st.columns([1, 1.4, 4])
    c[0].download_button("CSV", df.to_csv(index=False), f"{name}_{sid}.csv", "text/csv",
                         key=f"{name}_csv", on_click="ignore")
    c[1].download_button("LaTeX (booktabs)", dio.to_latex(df, caption=caption, label=f"tab:{name}"),
                         f"{name}_{sid}.tex", "text/plain", key=f"{name}_tex", on_click="ignore")


# ==================================================================== tabs
with tab_market:
    top = int(10 * -(-max(100, 1.5 * market.macs.max()) // 10))
    start = min(top, int(10 * -(-max(1.25 * result.price, 1.1 * market.macs.max()) // 10)))
    p_max = st.slider("Price axis maximum (USD/tCO2e)", 10, top, start, step=10, key="pmax")
    chart_block("market_curves", lambda n: charts.market_curves(market, result, p_max=p_max, note=n),
                "CCC demand and supply schedules.")

with tab_macc:
    sector = st.selectbox("Sector", sorted(firms["sector"].unique()))
    chart_block(f"macc_{sector}", lambda n: charts.macc_chart(market, result, sector, note=n),
                "Dark grey: abatement adopted at the equilibrium price.")

with tab_firms:
    chart_block("net_positions", lambda n: charts.net_positions(result, note=n),
                "Positive: net buyers. Negative: net sellers.")

with tab_tables:
    f = result.firms.copy()
    f["role"] = f["role"].map(ROLE_WORDS)
    st.subheader("Firm-level results")
    table_block("firm_results", f[list(FIRM_LABELS)].round(4).rename(columns=FIRM_LABELS), "Firm-level results")

    st.subheader("Profit decomposition")
    st.caption("USD million if output is in Mt.")
    table_block("profit_change", f[list(PROFIT_LABELS)].round(3).rename(columns=PROFIT_LABELS),
                "Decomposition of the change in profit")

    st.subheader("Sector-level results")
    sec = f.groupby("sector").agg(
        **{"Emissions": ("emissions", "sum"), "Permitted emissions": ("permitted", "sum"),
           "Net position (MtCO2e)": ("net_position", "sum"),
           "Change in profit": ("profit_change", "sum")},
    ).reset_index().rename(columns={"sector": "Sector"}).round(3)
    table_block("sector_results", sec, "Sector-level results")

with tab_scen:
    st.markdown(f"**Scenario ID:** `{sid}`")
    st.caption("Hash of data and settings; stamped on every export for reproducibility.")
    st.json({"data": data_label, "settings": asdict(policy)})
    st.download_button("Scenario settings (JSON)", json.dumps(
        {"scenario": sid, "data": data_label, "settings": asdict(policy)}, indent=2, default=str),
        f"scenario_{sid}.json", "application/json", on_click="ignore")
