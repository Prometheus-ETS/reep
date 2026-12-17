"""CCTS model lab: a Streamlit front end for the REEP paper's stylised market model."""

from __future__ import annotations

import json
from dataclasses import asdict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ccts import charts
from ccts import data_io as dio
from ccts.model import Market, Policy

st.set_page_config(page_title="CCTS model lab", layout="wide")

STATUS_TEXT = {
    "cleared": "Market clears.",
    "floor_binding": "Price floor binds: sellers hold a surplus at the floor.",
    "ceiling_binding": "Price ceiling binds: buyers face a shortfall at the ceiling.",
    "zero_price": "Market is long at a zero price: no scarcity.",
    "no_equilibrium": "No price within the search range clears the market.",
}

# =============================================================== sidebar: data
st.sidebar.header("Data")
source = st.sidebar.radio("Dataset", ["Toy economy", "Upload files"], label_visibility="collapsed")
toy_firms, toy_techs = dio.load_toy()

with st.sidebar.expander("Templates (toy data as an example)"):
    st.download_button("Firm table template", toy_firms.to_csv(index=False), "firms_template.csv",
                       "text/csv", on_click="ignore")
    st.download_button("Technology table template", toy_techs.to_csv(index=False), "techs_template.csv",
                       "text/csv", on_click="ignore")
    st.caption("Firm table: firm_id, sector, q0, e_b, e_t; optional p_y, elasticity, margin. "
               "Technology table: sector, tech, mac, and either delta_e (cut per unit of output) "
               "or potential (MtCO2e).")

if source == "Toy economy":
    firms_raw, techs_raw, data_label = toy_firms, toy_techs, "Toy economy"
else:
    f_up = st.sidebar.file_uploader("Firm table (CSV or Excel)", type=["csv", "xlsx", "xls"])
    t_up = st.sidebar.file_uploader("Technology table (CSV or Excel)", type=["csv", "xlsx", "xls"])
    if not (f_up and t_up):
        st.info("Upload a firm table and a technology table in the sidebar, or switch to the toy economy.")
        st.stop()
    firms_raw, techs_raw = dio.read_table(f_up), dio.read_table(t_up)
    data_label = f"Uploaded data ({f_up.name}, {t_up.name})"

errors, warnings = dio.check(firms_raw, techs_raw)
if errors:
    st.error("The data could not be used:\n\n" + "\n".join(f"- {e}" for e in errors))
    st.stop()

# ===================================================== sidebar: assumptions
st.sidebar.header("Assumptions")
with st.sidebar.expander("Sector defaults (used where firm values are missing)"):
    defaults = st.data_editor(
        dio.sector_defaults(firms_raw), hide_index=True, disabled=["sector"], key=f"defaults_{data_label}",
        column_config={
            "p_y": st.column_config.NumberColumn("Product price (USD/unit)", min_value=0.0),
            "elasticity": st.column_config.NumberColumn("Supply elasticity", min_value=0.0),
            "margin": st.column_config.NumberColumn("Profit margin", min_value=0.0, max_value=1.0),
        },
    )
firms, fill_notes = dio.complete_firms(firms_raw, defaults)
techs, tech_notes = dio.complete_techs(techs_raw, firms)
warnings += dio.sector_reach(firms, techs)

# ========================================================== sidebar: policy
st.sidebar.header("Policy")
mode_label = st.sidebar.radio("Instrument", ["Intensity standard", "Absolute cap"],
                              help="The cap fixes allocation on forecast output; the intensity standard "
                                   "allocates on actual output.")
mode = "intensity" if mode_label == "Intensity standard" else "cap"
stringency = st.sidebar.slider("Stringency (1 = targets as given)", 0.0, 3.0, 1.0, 0.05,
                               help="Scales every firm's required cut e_b minus e_t.")

shock_kind = st.sidebar.radio("Output shock", ["Same for all sectors", "By sector"], horizontal=True)
output_shock = {}
if shock_kind == "Same for all sectors":
    pct = st.sidebar.slider("Output vs forecast (%)", -30, 30, 0, 1)
    output_shock = {"all": 1 + pct / 100}
else:
    for s in sorted(firms["sector"].unique()):
        pct = st.sidebar.slider(f"Sector {s}: output vs forecast (%)", -30, 30, 0, 1, key=f"shock_{s}")
        output_shock[s] = 1 + pct / 100

c1, c2 = st.sidebar.columns(2)
use_floor = c1.checkbox("Price floor")
use_ceiling = c2.checkbox("Price ceiling")
floor = c1.number_input("Floor (USD)", 0.0, value=10.0, step=1.0, disabled=not use_floor)
ceiling = c2.number_input("Ceiling (USD)", 0.0, value=100.0, step=1.0, disabled=not use_ceiling)

macc_rule = st.sidebar.selectbox(
    "MACC allocation across firms", ["absolute", "proportional"],
    format_func=lambda r: {"absolute": "Same absolute cut for every firm",
                           "proportional": "Scaled to each firm's baseline intensity"}[r])
elasticity_on = st.sidebar.toggle("Output responds to costs", value=True,
                                  help="Off holds output fixed (elasticity zero).")

st.sidebar.header("Export")
note_in_exports = st.sidebar.checkbox("Include note line in exported charts", value=False)

policy = Policy(mode=mode, stringency=stringency, output_shock=output_shock,
                price_floor=floor if use_floor else None, price_ceiling=ceiling if use_ceiling else None,
                elasticity_on=elasticity_on, macc_rule=macc_rule)
if use_floor and use_ceiling and floor > ceiling:
    st.error("The price floor is above the ceiling.")
    st.stop()

# ================================================================== solve
market = Market(firms, techs, policy)
result = market.solve()
sid = charts.scenario_id(firms, techs, policy)
note = f"{data_label.split(' (')[0]}. {mode_label}. Scenario {sid}."

# ============================================================== headline
st.title("CCTS model lab")
st.caption(f"{data_label} · scenario {sid}")
if warnings:
    with st.expander(f"{len(warnings)} data warning(s)", expanded=False):
        for w in warnings:
            st.warning(w)

t = result.totals
m = st.columns(6)
m[0].metric("Credit price", f"${result.price:,.2f}")
m[1].metric("Traded volume", f"{t['traded_volume']:,.3f} Mt")
m[2].metric("Buyers / sellers", f"{t['n_buyers']} / {t['n_sellers']}")
m[3].metric("Emissions", f"{t['emissions']:,.2f} Mt",
            delta=f"{t['emissions'] - t['baseline_emissions']:+,.2f} vs baseline", delta_color="inverse")
m[4].metric("Permitted", f"{t['permitted']:,.2f} Mt")
m[5].metric("Output change", f"{t['output_change_pct']:+.2f}%")

msg = STATUS_TEXT[result.status]
if result.status == "floor_binding":
    msg += f" Surplus of {-result.imbalance:,.3f} Mt: the volume a supply adjustment would need to withdraw."
elif result.status in ("ceiling_binding", "no_equilibrium"):
    msg += f" Shortfall of {result.imbalance:,.3f} Mt."
if result.status == "cleared" and 0 < result.partial_share < 1:
    msg += f" Firms adopt {100 * result.partial_share:.1f}% of the technology priced at ${result.price:,.2f}."
(st.success if result.status == "cleared" else st.warning)(msg)


# ================================================================ helpers
def chart_block(name: str, build):
    """Show a chart and offer PDF, SVG, PNG and CSV downloads."""
    fig, data = build(note)
    st.image(charts.fig_bytes(fig, "png"), width="stretch")
    plt.close(fig)
    fig_x, _ = build(note if note_in_exports else None)
    cols = st.columns(4)
    stem = f"{name}_{sid}"
    for col, fmt, mime in zip(cols[:3], ["pdf", "svg", "png"], ["application/pdf", "image/svg+xml", "image/png"]):
        col.download_button(fmt.upper(), charts.fig_bytes(fig_x, fmt), f"{stem}.{fmt}", mime,
                            key=f"{stem}_{fmt}", on_click="ignore")
    cols[3].download_button("CSV (data)", data.to_csv(index=False), f"{stem}.csv", "text/csv",
                            key=f"{stem}_csv", on_click="ignore")
    plt.close(fig_x)


def table_block(name: str, df: pd.DataFrame, caption: str):
    st.dataframe(df, hide_index=True)
    c = st.columns(4)
    c[0].download_button("CSV", df.to_csv(index=False), f"{name}_{sid}.csv", "text/csv",
                         key=f"{name}_csv", on_click="ignore")
    c[1].download_button("LaTeX (booktabs)", dio.to_latex(df, caption=caption, label=f"tab:{name}"),
                         f"{name}_{sid}.tex", "text/plain", key=f"{name}_tex", on_click="ignore")


# =================================================================== tabs
tab_market, tab_macc, tab_firms, tab_tables, tab_scenario = st.tabs(
    ["Market", "MACCs", "Firm positions", "Tables", "Scenario"])

with tab_market:
    p_max = st.slider("Price axis maximum (USD)", 10, int(max(100, 1.5 * market.macs.max())),
                      int(max(1.25 * result.price, 1.1 * market.macs.max())), key="pmax")
    chart_block("market_curves", lambda n: charts.market_curves(market, result, p_max=p_max, note=n))

with tab_macc:
    sector = st.selectbox("Sector", sorted(firms["sector"].unique()))
    chart_block(f"macc_{sector}", lambda n: charts.macc_chart(market, result, sector, note=n))

with tab_firms:
    chart_block("net_positions", lambda n: charts.net_positions(result, note=n))

with tab_tables:
    f = result.firms
    firm_cols = ["firm_id", "sector", "role", "q_baseline", "q", "e_b", "e_t", "intensity", "emissions",
                 "permitted", "net_position"]
    st.subheader("Firm results")
    table_block("firm_results", f[firm_cols].round(4), "Firm-level results")

    st.subheader("Profit decomposition (USD million if output in Mt)")
    prof = f[["firm_id", "sector", "profit_baseline", "output_effect", "technology_effect",
              "carbon_market_effect", "profit_change"]].round(3)
    table_block("profit_decomposition", prof, "Decomposition of profit change")

    st.subheader("Sector summary")
    sec = f.groupby("sector").agg(
        emissions=("emissions", "sum"), permitted=("permitted", "sum"), net_position=("net_position", "sum"),
        output_effect=("output_effect", "sum"), technology_effect=("technology_effect", "sum"),
        carbon_market_effect=("carbon_market_effect", "sum"), profit_change=("profit_change", "sum"),
    ).reset_index().round(3)
    table_block("sector_summary", sec, "Sector-level results")

with tab_scenario:
    st.write(f"**Scenario ID:** `{sid}`. The same data and settings always give the same ID.")
    st.json({"data": data_label, "policy": asdict(policy)})
    for n in fill_notes + tech_notes:
        st.caption(n)
    st.download_button("Scenario settings (JSON)", json.dumps({"scenario": sid, "data": data_label,
                       "policy": asdict(policy)}, indent=2, default=str),
                       f"scenario_{sid}.json", "application/json", on_click="ignore")
    st.caption("Model notes: product prices are held fixed (no cost pass-through), so output responses, "
               "especially under the cap, are upper bounds. Single compliance year, no banking.")
