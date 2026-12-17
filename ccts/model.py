"""Stylised partial-equilibrium model of an intensity-based baseline-and-credit market.

Implements the firm and market equations of Section 4 of the REEP paper, with two
additions agreed for the tool:

1. Partial adoption of the marginal technology, so the market clears exactly when
   the price sits on a step of the MACC.
2. A cap mode (fixed allocation on forecast output), for intensity-versus-cap
   comparisons in Section 5.1.

Notation follows Section 5.1 of the paper where the two differ:
    e_b  baseline intensity (tCO2e per unit of output)
    e_t  target intensity
    q0   forecast (baseline) output
Prices and MACs are in USD per tCO2e; output in the firm's own unit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

FIRM_COLUMNS = ["firm_id", "sector", "q0", "e_b", "e_t", "p_y", "elasticity", "margin"]
TECH_COLUMNS = ["sector", "tech", "mac", "delta_e"]

_TOL = 1e-12


@dataclass
class Policy:
    """Scenario settings. Defaults reproduce the base intensity standard."""

    mode: str = "intensity"            # "intensity" or "cap"
    stringency: float = 1.0            # scales the required cut e_b - e_t
    output_shock: dict = field(default_factory=dict)  # sector -> multiplier; key "all" applies to every sector
    price_floor: Optional[float] = None
    price_ceiling: Optional[float] = None
    elasticity_on: bool = True         # False holds output fixed (epsilon = 0)
    macc_rule: str = "absolute"        # "absolute": same delta_e for every firm in a sector
                                       # "proportional": delta_e scaled by firm e_b / sector mean e_b
    search_max: float = 1e5            # upper bound of the price search when no ceiling is set


@dataclass
class Result:
    price: float
    partial_share: float       # share of the marginal technology adopted at the clearing price
    status: str                # "cleared", "floor_binding", "ceiling_binding", "zero_price", "no_equilibrium"
    imbalance: float           # net demand at the reported price (MtCO2e if output in Mt)
    firms: pd.DataFrame
    totals: dict


class Market:
    """Holds prepared arrays for one dataset and one policy, and solves for equilibrium."""

    def __init__(self, firms: pd.DataFrame, techs: pd.DataFrame, policy: Policy | None = None):
        self.policy = policy or Policy()
        _validate(firms, techs)
        self.firms_in = firms.reset_index(drop=True).copy()
        self.techs_in = techs.reset_index(drop=True).copy()
        self._prepare()

    # ------------------------------------------------------------------ setup
    def _prepare(self) -> None:
        f, pol = self.firms_in, self.policy
        shock = f["sector"].map(lambda s: pol.output_shock.get(s, pol.output_shock.get("all", 1.0))).to_numpy(float)

        self.q_forecast = f["q0"].to_numpy(float)
        self.q_actual0 = self.q_forecast * shock          # pre-policy output after the shock
        self.e_b = f["e_b"].to_numpy(float)
        self.e_t = self.e_b - pol.stringency * (self.e_b - f["e_t"].to_numpy(float))
        self.p_y = f["p_y"].to_numpy(float)
        self.eps = f["elasticity"].to_numpy(float) if pol.elasticity_on else np.zeros(len(f))
        self.pi0 = self.q_actual0 * self.p_y * f["margin"].to_numpy(float)

        # Technology matrix: rows = firms, columns = distinct MAC levels.
        self.macs = np.sort(self.techs_in["mac"].unique().astype(float))
        D = np.zeros((len(f), len(self.macs)))
        sector_mean_eb = (
            f.assign(w=self.q_forecast * self.e_b).groupby("sector")["w"].sum()
            / f.assign(w=self.q_forecast).groupby("sector")["w"].sum()
        )
        for _, t in self.techs_in.iterrows():
            k = int(np.searchsorted(self.macs, t["mac"]))
            rows = (f["sector"] == t["sector"]).to_numpy()
            de = float(t["delta_e"])
            if pol.macc_rule == "proportional":
                D[rows, k] += de * self.e_b[rows] / sector_mean_eb[t["sector"]]
            else:
                D[rows, k] += de
        self.D = D

    # ------------------------------------------------------------- firm block
    def _weights(self, p: float, x: float) -> np.ndarray:
        """Adoption weight per MAC level: 1 below p, x at p, 0 above."""
        w = np.where(self.macs < p - _TOL, 1.0, 0.0)
        w[np.abs(self.macs - p) <= _TOL] = x
        return w

    def firm_response(self, p: float, x: float = 1.0) -> dict:
        w = self._weights(p, x)
        aj = self.D @ w                            # intensity reduction achieved
        tc = self.D @ (w * self.macs)              # technology cost per unit of output
        if self.policy.mode == "intensity":
            du = p * ((self.e_b - self.e_t) - aj) + tc   # net carbon cost on the marginal unit
        elif self.policy.mode == "cap":
            du = p * (self.e_b - aj) + tc                # full carbon cost; allocation is lump-sum
        else:
            raise ValueError(f"unknown mode {self.policy.mode!r}")
        delta = du / self.p_y
        q = self.q_actual0 * np.power(np.clip(1.0 - delta, 0.0, None), self.eps)
        E = q * (self.e_b - aj)
        A = q * self.e_t if self.policy.mode == "intensity" else self.q_forecast * self.e_t
        N = E - A
        return dict(aj=aj, tc=tc, du=du, delta=delta, q=q, E=E, A=A, N=N)

    def imbalance(self, p: float, x: float = 1.0) -> float:
        return float(self.firm_response(p, x)["N"].sum())

    # ------------------------------------------------------------ equilibrium
    def solve(self) -> Result:
        pol = self.policy
        L = pol.price_floor if pol.price_floor is not None else 0.0
        U = pol.price_ceiling if pol.price_ceiling is not None else pol.search_max
        is_bp = lambda p: bool(np.any(np.abs(self.macs - p) <= _TOL))

        # Market long even at the lowest admissible price.
        # Adopting more of a technology priced at L only adds supply, so x = 0 is used here.
        g_L0 = self.imbalance(L, 0.0)
        if abs(g_L0) <= 1e-12:
            return self._result(L, 0.0, "cleared")
        if g_L0 < 0:
            status = "floor_binding" if pol.price_floor is not None else "zero_price"
            return self._result(L, 0.0, status)

        # Market short even at the highest admissible price.
        if self.imbalance(U, 1.0) > 0:
            status = "ceiling_binding" if pol.price_ceiling is not None else "no_equilibrium"
            return self._result(U, 1.0, status)

        points = [L] + [b for b in self.macs if L < b < U] + [U]
        for i, b in enumerate(points):
            gl, gr = self.imbalance(b, 0.0), self.imbalance(b, 1.0)
            if gl >= 0 >= gr:
                x = 0.0 if gl == gr else gl / (gl - gr)
                return self._result(b, x if is_bp(b) else 1.0, "cleared")
            if i + 1 < len(points):
                a, c = b, points[i + 1]
                if gr > 0 > self.imbalance(c, 0.0):
                    return self._result(self._bisect(a, c), 1.0, "cleared")
        raise RuntimeError("no equilibrium found in the scan; check data")

    def _bisect(self, a: float, c: float, iters: int = 200) -> float:
        # Technology set is fixed on the open interval (a, c); imbalance is decreasing there.
        lo, hi = a, c
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if self.imbalance(mid, 1.0) > 0:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-10:
                break
        return 0.5 * (lo + hi)

    # ---------------------------------------------------------------- results
    def _result(self, p: float, x: float, status: str) -> Result:
        r = self.firm_response(p, x)
        q_ratio = np.divide(r["q"], self.q_actual0, out=np.zeros_like(r["q"]), where=self.q_actual0 > 0)
        out_eff = self.pi0 * (q_ratio - 1.0)
        tech_eff = -r["tc"] * r["q"]
        carbon_eff = -p * r["N"]
        df = self.firms_in[["firm_id", "sector"]].copy()
        df["q_baseline"] = self.q_actual0
        df["q"] = r["q"]
        df["e_b"] = self.e_b
        df["e_t"] = self.e_t
        df["intensity_cut"] = r["aj"]
        df["intensity"] = self.e_b - r["aj"]
        df["emissions"] = r["E"]
        df["permitted"] = r["A"]
        df["net_position"] = r["N"]
        df["role"] = np.where(r["N"] > _TOL, "buyer", np.where(r["N"] < -_TOL, "seller", "balanced"))
        df["profit_baseline"] = self.pi0
        df["output_effect"] = out_eff
        df["technology_effect"] = tech_eff
        df["carbon_market_effect"] = carbon_eff
        df["profit_change"] = out_eff + tech_eff + carbon_eff
        imb = float(r["N"].sum())
        totals = dict(
            price=p,
            emissions=float(r["E"].sum()),
            permitted=float(r["A"].sum()),
            baseline_emissions=float((self.q_actual0 * self.e_b).sum()),
            traded_volume=float(r["N"][r["N"] > 0].sum()),
            n_buyers=int((r["N"] > _TOL).sum()),
            n_sellers=int((r["N"] < -_TOL).sum()),
            output_change_pct=float(100 * (r["q"].sum() / self.q_actual0.sum() - 1)),
        )
        return Result(price=p, partial_share=x, status=status, imbalance=imb, firms=df, totals=totals)

    def curves(self, prices: np.ndarray) -> pd.DataFrame:
        """Market demand D(p) and supply S(p) for plotting (right-continuous at MAC steps)."""
        rows = []
        for p in prices:
            N = self.firm_response(float(p), 1.0)["N"]
            rows.append((p, N[N > 0].sum(), -N[N < 0].sum()))
        return pd.DataFrame(rows, columns=["price", "demand", "supply"])


def _validate(firms: pd.DataFrame, techs: pd.DataFrame) -> None:
    missing = [c for c in FIRM_COLUMNS if c not in firms.columns]
    if missing:
        raise ValueError(f"firm table is missing columns: {missing}")
    missing = [c for c in TECH_COLUMNS if c not in techs.columns]
    if missing:
        raise ValueError(f"technology table is missing columns: {missing}")
    if firms["firm_id"].duplicated().any():
        raise ValueError("duplicate firm_id values")
    if (firms["e_t"] > firms["e_b"]).any():
        bad = firms.loc[firms["e_t"] > firms["e_b"], "firm_id"].tolist()
        raise ValueError(f"target intensity above baseline for: {bad}")
    no_macc = set(firms["sector"]) - set(techs["sector"])
    if no_macc:
        raise ValueError(f"sectors with no technologies: {sorted(no_macc)}")


def solve(firms: pd.DataFrame, techs: pd.DataFrame, policy: Policy | None = None) -> Result:
    return Market(firms, techs, policy).solve()
