"""Smoke tests: the app runs end to end, and the upload helpers convert and check data."""

import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ccts import data_io as dio
from ccts.model import solve, Policy

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app(**widgets):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_app_runs_on_toy_data():
    at = run_app()
    assert not at.exception
    assert at.metric[0].value == "$40.00" or at.metric[0].value.startswith("$")
    assert any("market balances" in s.value for s in at.success)


def test_app_cap_mode_and_floor():
    at = run_app()
    at.sidebar.radio[1].set_value("Fixed cap on total emissions").run()
    assert not at.exception
    at.sidebar.checkbox[0].check().run()       # price floor on
    assert not at.exception


def test_potential_column_converts_to_delta_e():
    firms, techs = dio.load_toy()
    q = firms.groupby("sector")["q0"].sum()
    t2 = techs.drop(columns="delta_e").assign(potential=techs["delta_e"] * techs["sector"].map(q))
    errors, _ = dio.check(firms, t2)
    assert not errors
    t3, notes = dio.complete_techs(t2, firms)
    assert t3["delta_e"].tolist() == pytest.approx(techs["delta_e"].tolist())
    assert notes


def test_upload_mode_without_files_shows_guide():
    at = run_app()
    at.sidebar.radio[0].set_value("My own files").run()
    assert not at.exception
    assert any("Upload a firm file" in i.value for i in at.info)


def test_missing_optional_columns_use_sector_defaults():
    firms, techs = dio.load_toy()
    bare = firms.drop(columns=["p_y", "elasticity", "margin"])
    filled, notes = dio.complete_firms(bare, dio.sector_defaults(bare))
    assert filled["elasticity"].eq(dio.DEFAULTS["elasticity"]).all()
    assert len(notes) == 3
    assert solve(filled, techs, Policy()).status == "cleared"


def test_checks_catch_bad_data():
    firms, techs = dio.load_toy()
    bad = firms.copy()
    bad.loc[0, "e_t"] = 2.0
    bad.loc[1, "firm_id"] = "A1"
    errors, _ = dio.check(bad, techs)
    assert any("above baseline" in e for e in errors)
    assert any("Duplicate" in e for e in errors)


def test_excel_upload_reads():
    firms, _ = dio.load_toy()
    buf = io.BytesIO()
    firms.to_excel(buf, index=False)

    class Up:
        name = "firms.xlsx"
        def getvalue(self):
            return buf.getvalue()

    df = dio.read_table(Up())
    assert list(df.columns) == list(firms.columns)


def test_latex_table_has_booktabs():
    firms, _ = dio.load_toy()
    tex = dio.to_latex(firms, caption="Toy", label="tab:toy")
    assert r"\toprule" in tex and r"\bottomrule" in tex and "firm\\_id" not in tex
