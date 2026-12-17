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
    "cleared": "The market balances: credits offered equal credits wanted.",
    "floor_binding": "The minimum price applies: sellers are left with credits nobody buys.",
    "ceiling_binding": "The maximum price applies: buyers cannot find enough credits.",
    "zero_price": "Credits are worth nothing: firms have more than enough without trading.",
    "no_equilibrium": "No price balances the market: even the most expensive options cannot close the gap.",
}

FIRM_LABELS = {
    "firm_id": "Firm", "sector": "Sector", "role": "Buyer or seller",
    "q_baseline": "Production before policy", "q": "Production with policy",
    "e_b": "Baseline emissions per unit", "e_t": "Target emissions per unit",
    "intensity": "Actual emissions per unit", "emissions": "Total emissions",
    "permitted": "Emissions allowed by target", "net_position": "Credits bought (+) or sold (-)",
}
PROFIT_LABELS = {
    "firm_id": "Firm", "sector": "Sector", "profit_baseline": "Profit before policy",
    "output_effect": "Change from production", "technology_effect": "Cost of cutting emissions",
    "carbon_market_effect": "Credits bought or sold", "profit_change": "Total change in profit",
}
ROLE_WORDS = {"buyer": "Buyer", "seller": "Seller", "balanced": "Neither"}

# ================================================================= header
st.title("CCTS Model Lab")
st.markdown("**Subham Shrivastava**")
st.caption("A simple model of India's carbon credit market (CCTS), built for the REEP paper. "
           "Change the settings on the left and see what happens to prices, trading and emissions.")
summary = st.container()

# =============================================================== sidebar: data
st.sidebar.header("1. Data")
source = st.sidebar.radio("Which data?", ["Example data (4 firms)", "My own files"])
toy_firms, toy_techs = dio.load_toy()

if source.startswith("Example"):
    firms_raw, techs_raw, data_label = toy_firms, toy_techs, "Example data"
else:
    st.sidebar.caption("See the Data guide tab for the exact file layout.")
    f_up = st.sidebar.file_uploader("Firm file (CSV or Excel)", type=["csv", "xlsx", "xls"])
    t_up = st.sidebar.file_uploader("Technology file (CSV or Excel)", type=["csv", "xlsx", "xls"])
    firms_raw = techs_raw = None
    if f_up and t_up:
        firms_raw, techs_raw = dio.read_table(f_up), dio.read_table(t_up)
        data_label = f"Your data ({f_up.name}, {t_up.name})"

# ========================================================== sidebar: policy
st.sidebar.header("2. Policy")
mode_label = st.sidebar.radio(
    "Type of target",
    ["Emissions per unit (CCTS design)", "Fixed cap on total emissions"],
    help="The CCTS sets a target for emissions per tonne of product. The fixed cap is shown for comparison: "
         "it sets total emissions in advance, based on forecast production.")
mode = "intensity" if mode_label.startswith("Emissions per unit") else "cap"
stringency = st.sidebar.slider(
    "How strict are the targets?", 0.0, 3.0, 1.0, 0.05,
    help="1 means the targets as given. 2 means every firm must cut twice as much. 0 means no cut at all.")

shock_kind = st.sidebar.radio("Production compared with forecast", ["Same for all sectors", "Different by sector"])
output_shock = {}
sectors_for_shock = sorted((firms_raw if firms_raw is not None else toy_firms)["sector"].unique())
if shock_kind == "Same for all sectors":
    pct = st.sidebar.slider("Production higher (+) or lower (-) than forecast, %", -30, 30, 0, 1)
    output_shock = {"all": 1 + pct / 100}
else:
    for s in sectors_for_shock:
        pct = st.sidebar.slider(f"{s}: production vs forecast, %", -30, 30, 0, 1, key=f"shock_{s}")
        output_shock[s] = 1 + pct / 100

use_floor = st.sidebar.checkbox("Set a minimum credit price")
floor = st.sidebar.number_input("Minimum price (USD per tonne)", 0.0, value=10.0, step=1.0) if use_floor else 0.0
use_ceiling = st.sidebar.checkbox("Set a maximum credit price")
ceiling = st.sidebar.number_input("Maximum price (USD per tonne)", 0.0, value=100.0, step=1.0) if use_ceiling else 0.0

st.sidebar.header("3. Model choices")
macc_rule = st.sidebar.radio(
    "How abatement options apply to firms in a sector",
    ["absolute", "proportional"],
    format_func=lambda r: {"absolute": "Every firm can cut the same amount per tonne",
                           "proportional": "Dirtier firms can cut more per tonne"}[r])
elasticity_on = st.sidebar.toggle(
    "Firms can change how much they produce", value=True,
    help="If off, production stays fixed and firms can only cut emissions per tonne.")

st.sidebar.header("4. Downloads")
note_in_exports = st.sidebar.checkbox("Add a source note under downloaded charts", value=False)

# =================================================================== tabs
tab_market, tab_macc, tab_firms, tab_tables, tab_assump, tab_guide, tab_scen = st.tabs(
    ["Market", "Abatement costs", "Buyers and sellers", "Tables", "Assumptions", "Data guide",
     "Scenario details"])

# --------------------------------------------------------- data guide (always)
with tab_guide:
    st.subheader("How to prepare your files")
    for rule in dio.UPLOAD_RULES:
        st.markdown(f"- {rule}")
    st.markdown("**Type** shows whether a column is measured data or an assumption you choose.")
    st.markdown("#### File 1: firms")
    st.dataframe(dio.FIRM_GUIDE, hide_index=True)
    st.markdown("#### File 2: abatement options (technologies)")
    st.dataframe(dio.TECH_GUIDE, hide_index=True)
    st.markdown("#### Templates")
    st.caption("These are the example data. Replace the rows with your own and keep the column names.")
    g1, g2 = st.columns(2)
    g1.download_button("Firm file template (CSV)", toy_firms.to_csv(index=False), "firms_template.csv",
                       "text/csv", on_click="ignore")
    g2.download_button("Technology file template (CSV)", toy_techs.to_csv(index=False), "techs_template.csv",
                       "text/csv", on_click="ignore")

if firms_raw is None:
    with summary:
        st.info("Upload a firm file and a technology file in the sidebar, or choose the example data. "
                "The Data guide tab shows the layout.")
    st.stop()

errors, warnings = dio.check(firms_raw, techs_raw)
if errors:
    with summary:
        st.error("These files cannot be used yet:\n\n" + "\n".join(f"- {e}" for e in errors)
                 + "\n\nThe Data guide tab shows the layout the tool expects.")
    st.stop()

# ------------------------------------------------------------ assumptions
with tab_assump:
    st.subheader("Values the tool assumes")
    st.caption("Used only where your firm file leaves these columns out or empty. You can edit them here.")
    defaults = st.data_editor(
        dio.sector_defaults(firms_raw), hide_index=True, disabled=["sector"], key=f"defaults_{data_label}",
        column_config={
            "sector": st.column_config.TextColumn("Sector"),
            "p_y": st.column_config.NumberColumn("Selling price (USD per tonne)", min_value=0.0),
            "elasticity": st.column_config.NumberColumn("How much production responds", min_value=0.0),
            "margin": st.column_config.NumberColumn("Profit margin (0 to 1)", min_value=0.0, max_value=1.0),
        },
    )

firms, fill_notes = dio.complete_firms(firms_raw, defaults)
techs, tech_notes = dio.complete_techs(techs_raw, firms)
warnings += dio.sector_reach(firms, techs)

with tab_assump:
    if fill_notes or tech_notes:
        st.markdown("**Filled in by the tool for this run:**")
        for n in fill_notes + tech_notes:
            st.markdown(f"- {n}")
    else:
        st.markdown("Your firm file has its own values for all of these, so the table above is not used.")
    st.subheader("How the model works")
    st.markdown("""
- Each firm has a target for **emissions per tonne of product**. If it does better than its target, it earns
  credits it can sell. If it does worse, it must buy credits.
- Each firm uses **every abatement option that costs less than the credit price**. If the price lands exactly
  on an option's cost, firms use only part of that option, just enough to balance the market.
- The **credit price** is the price at which credits offered equal credits wanted.
- Firms can **produce more or less** when their costs change (unless you switch this off).
- **Product prices stay fixed**: firms cannot pass carbon costs on to their customers. Changes in production,
  especially under a fixed cap, are therefore probably larger than in reality.
- The model covers **one compliance year**. Firms cannot save credits for later years (no banking yet).
- Trading is free and every firm can trade with every other firm.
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
short_mode = "Intensity target" if mode == "intensity" else "Fixed cap"
note = f"{data_label.split(' (')[0]}. {short_mode}. Scenario {sid}."

# ============================================================== summary
t = result.totals
with summary:
    m = st.columns(6)
    m[0].metric("Credit price", f"${result.price:,.2f}", help="USD per tonne of CO2e")
    m[1].metric("Credits traded", f"{t['traded_volume']:,.3f} Mt", help="Million tonnes of CO2e")
    m[2].metric("Firms buying / selling", f"{t['n_buyers']} / {t['n_sellers']}")
    m[3].metric("Total emissions", f"{t['emissions']:,.2f} Mt",
                delta=f"{t['emissions'] - t['baseline_emissions']:+,.2f} Mt vs no policy", delta_color="inverse")
    m[4].metric("Allowed by targets", f"{t['permitted']:,.2f} Mt")
    m[5].metric("Change in production", f"{t['output_change_pct']:+.2f}%")

    msg = STATUS_TEXT[result.status]
    if result.status == "floor_binding":
        msg += f" Unsold credits: {-result.imbalance:,.3f} Mt. This is how much a regulator would need to withdraw."
    elif result.status in ("ceiling_binding", "no_equilibrium"):
        msg += f" Missing credits: {result.imbalance:,.3f} Mt."
    if result.status == "cleared" and 0 < result.partial_share < 1:
        msg += (f" At this price firms use {100 * result.partial_share:.1f}% of the option that costs "
                f"${result.price:,.2f}.")
    (st.success if result.status == "cleared" else st.warning)(msg)
    if warnings:
        with st.expander(f"{len(warnings)} thing(s) to check in the data"):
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
    cols[3].download_button("Chart data (CSV)", data.to_csv(index=False), f"{stem}.csv", "text/csv",
                            key=f"{stem}_csv", on_click="ignore")
    plt.close(fig_x)


def table_block(name: str, df: pd.DataFrame, caption: str):
    st.dataframe(df, hide_index=True)
    c = st.columns([1, 1.4, 4])
    c[0].download_button("CSV", df.to_csv(index=False), f"{name}_{sid}.csv", "text/csv",
                         key=f"{name}_csv", on_click="ignore")
    c[1].download_button("LaTeX table", dio.to_latex(df, caption=caption, label=f"tab:{name}"),
                         f"{name}_{sid}.tex", "text/plain", key=f"{name}_tex", on_click="ignore")


# ==================================================================== tabs
with tab_market:
    top = int(10 * -(-max(100, 1.5 * market.macs.max()) // 10))
    start = min(top, int(10 * -(-max(1.25 * result.price, 1.1 * market.macs.max()) // 10)))
    p_max = st.slider("Highest price shown on the chart (USD)", 10, top, start, step=10, key="pmax")
    chart_block("market_curves", lambda n: charts.market_curves(market, result, p_max=p_max, note=n),
                "Solid line: credits that buyers need at each price. Dashed line: credits that sellers offer. "
                "The dot is where they meet.")

with tab_macc:
    sector = st.selectbox("Sector", sorted(firms["sector"].unique()))
    chart_block(f"macc_{sector}", lambda n: charts.macc_chart(market, result, sector, note=n),
                "Each block is one abatement option: its height is the cost per tonne, its width is how much it "
                "can cut. Dark grey is what firms use at the current credit price.")

with tab_firms:
    chart_block("net_positions", lambda n: charts.net_positions(result, note=n),
                "Bars to the right: firms that buy credits. Bars to the left: firms that sell credits.")

with tab_tables:
    f = result.firms.copy()
    f["role"] = f["role"].map(ROLE_WORDS)
    st.subheader("Results by firm")
    table_block("firm_results", f[list(FIRM_LABELS)].round(4).rename(columns=FIRM_LABELS), "Results by firm")

    st.subheader("Where each firm's profit change comes from")
    st.caption("USD million if production is in million tonnes.")
    table_block("profit_change", f[list(PROFIT_LABELS)].round(3).rename(columns=PROFIT_LABELS),
                "Sources of the change in profit")

    st.subheader("Results by sector")
    sec = f.groupby("sector").agg(
        **{"Total emissions": ("emissions", "sum"), "Emissions allowed by target": ("permitted", "sum"),
           "Credits bought (+) or sold (-)": ("net_position", "sum"),
           "Total change in profit": ("profit_change", "sum")},
    ).reset_index().rename(columns={"sector": "Sector"}).round(3)
    table_block("sector_results", sec, "Results by sector")

with tab_scen:
    st.markdown(f"**Scenario code:** `{sid}`")
    st.caption("This code is printed on every download. The same data and settings always give the same code, "
               "so any chart can be traced back to how it was made.")
    st.json({"data": data_label, "settings": asdict(policy)})
    st.download_button("Download these settings (JSON)", json.dumps(
        {"scenario": sid, "data": data_label, "settings": asdict(policy)}, indent=2, default=str),
        f"scenario_{sid}.json", "application/json", on_click="ignore")
