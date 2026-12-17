"""Checks the model core against the toy economy solved by hand.

With output held fixed (epsilon = 0) every number below can be verified with a pencil.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ccts.model import Market, Policy, solve

DATA = Path(__file__).resolve().parents[1] / "data" / "toy"
FIRMS = pd.read_csv(DATA / "firms.csv")
TECHS = pd.read_csv(DATA / "techs.csv")


def fixed_output(**kw):
    return Policy(elasticity_on=False, **kw)


# ---------------------------------------------------------------- hand table
@pytest.mark.parametrize(
    "price, expected",
    [(15, 0.6), (19.99, 0.6), (20, 0.1), (39.99, 0.1), (49.99, -0.7)],
)
def test_imbalance_matches_hand_table(price, expected):
    m = Market(FIRMS, TECHS, fixed_output())
    assert m.imbalance(price, 1.0) == pytest.approx(expected)


def test_equilibrium_with_partial_adoption():
    r = solve(FIRMS, TECHS, fixed_output())
    assert r.status == "cleared"
    assert r.price == pytest.approx(40.0)
    assert r.partial_share == pytest.approx(0.125)       # one-eighth of A's Tech 3
    assert r.imbalance == pytest.approx(0.0, abs=1e-12)
    N = r.firms.set_index("firm_id")["net_position"]
    assert N["A1"] == pytest.approx(-0.30)
    assert N["A2"] == pytest.approx(-0.20)
    assert N["B1"] == pytest.approx(0.20)
    assert N["B2"] == pytest.approx(0.30)
    assert r.totals["traded_volume"] == pytest.approx(0.5)


# ------------------------------------------------------------- 5.1 mechanics
def test_uniform_output_shock_leaves_intensity_price_unchanged():
    base = solve(FIRMS, TECHS, fixed_output())
    shocked = solve(FIRMS, TECHS, fixed_output(output_shock={"all": 1.2}))
    assert shocked.price == pytest.approx(base.price)
    assert shocked.partial_share == pytest.approx(base.partial_share)
    assert shocked.totals["emissions"] == pytest.approx(1.2 * base.totals["emissions"])


def test_cap_equals_intensity_without_shock():
    i = solve(FIRMS, TECHS, fixed_output(mode="intensity"))
    c = solve(FIRMS, TECHS, fixed_output(mode="cap"))
    assert c.price == pytest.approx(i.price)
    assert c.partial_share == pytest.approx(i.partial_share)


def test_cap_cannot_absorb_output_growth_when_output_is_fixed():
    # +10% output: cap needs 5.4 Mt of abatement, the full MACC offers 4.51 Mt.
    c = solve(FIRMS, TECHS, fixed_output(mode="cap", output_shock={"all": 1.1}))
    assert c.status == "no_equilibrium"
    assert c.imbalance == pytest.approx(5.4 - 4.51)
    i = solve(FIRMS, TECHS, fixed_output(mode="intensity", output_shock={"all": 1.1}))
    assert i.price == pytest.approx(40.0)


def test_cap_clears_through_output_when_elasticity_is_on():
    # Output cuts do the work the MACC cannot: emissions land exactly on the cap.
    c = solve(FIRMS, TECHS, Policy(mode="cap", output_shock={"all": 1.1}))
    assert c.status == "cleared"
    assert c.totals["emissions"] == pytest.approx(34.2)   # sum of q0 * e_t
    assert c.totals["output_change_pct"] < 0


# ------------------------------------------------------------- 5.2 mechanics
def test_price_floor_reports_surplus():
    r = solve(FIRMS, TECHS, fixed_output(price_floor=45))
    assert r.status == "floor_binding"
    assert r.price == 45
    assert -r.imbalance == pytest.approx(0.7)             # volume to withdraw


def test_price_ceiling_reports_shortfall():
    r = solve(FIRMS, TECHS, fixed_output(price_ceiling=30))
    assert r.status == "ceiling_binding"
    assert r.imbalance == pytest.approx(0.1)              # volume to issue


# ------------------------------------------------------------------ identities
def test_profit_decomposition_adds_up():
    r = solve(FIRMS, TECHS, Policy())
    f = r.firms
    parts = f["output_effect"] + f["technology_effect"] + f["carbon_market_effect"]
    assert np.allclose(parts, f["profit_change"])


def test_market_clears_with_elasticity_on():
    r = solve(FIRMS, TECHS, Policy())
    assert r.status == "cleared"
    assert r.imbalance == pytest.approx(0.0, abs=1e-8)


def test_proportional_macc_rule_keeps_sector_potential():
    a = Market(FIRMS, TECHS, Policy(macc_rule="absolute"))
    p = Market(FIRMS, TECHS, Policy(macc_rule="proportional"))
    w = FIRMS["q0"].to_numpy()
    for s in ["A", "B"]:
        rows = (FIRMS["sector"] == s).to_numpy()
        assert (w[rows] @ p.D[rows]).sum() == pytest.approx((w[rows] @ a.D[rows]).sum())
