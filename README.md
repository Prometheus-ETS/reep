# CCTS model lab

A small tool for the REEP paper on India's Carbon Credit Trading Scheme. It solves the stylised
market model from Section 4 of the paper, lets you change data and policy settings, and exports
publication-style charts and tables.

## What is here

| Path | What it does |
|---|---|
| `ccts/model.py` | The model: firm responses, market clearing (with partial adoption of the marginal technology), intensity or cap mode |
| `ccts/charts.py` | Monochrome, Stata-style charts and exports (PDF, SVG, PNG, CSV) |
| `ccts/data_io.py` | Reading uploads, plain-language data checks, sector defaults, LaTeX tables |
| `app.py` | The Streamlit app |
| `data/toy/` | The four-firm toy economy, also used as the upload template |
| `tests/` | Hand-check tests on the toy economy and app smoke tests |

## Data format

**Firm table** (CSV or Excel): `firm_id, sector, q0, e_b, e_t`, and optionally `p_y, elasticity, margin`.
Missing optional values are filled from sector defaults set in the app.

**Technology table**: `sector, tech, mac`, plus either `delta_e` (intensity cut per unit of output)
or `potential` (MtCO2e, converted using sector output).

Units: output in Mt (or any unit, used consistently), intensities in tCO2e per unit of output,
prices and MACs in USD per tCO2e.

## Run locally

```
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Sign in at share.streamlit.io with GitHub.
2. Create an app from this repository, branch `main`, main file `app.py`.
3. In the app's Share settings, keep it private and invite viewers by email.

## Model notes

- Product prices are fixed (no cost pass-through), so output responses, especially under the cap,
  are upper bounds.
- Single compliance year; no banking yet.
- Every chart and table is stamped with a scenario ID: a hash of the data and settings.
