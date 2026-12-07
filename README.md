# nyc-cre-signal

Signals for Manhattan commercial real estate built only from public NYC data. The end goal is one view of where pricing is running ahead of or behind the market, by neighborhood and asset class.

First piece: valuation. DOF sales 2016-2025 joined to PLUTO lot data, a data quality pass, and a comps baseline the ML models have to beat.

## Setup

```bash
cp .env.example .env          # NYC Open Data app token, optional but avoids throttling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make baseline                 # downloads raw data on first run
make test
```

## Data quality

Most Manhattan sale records can't be used to price a building per square foot:

| | rows |
|---|---:|
| sale records 2016-2025 | 185,836 |
| no gross sqft (condo / coop units) | 160,187 |
| price under $10k (deed transfers) | 39,449 |
| portfolio sales (one price on several lots) | 13,442 |
| usable for $/sqft | 13,528 (7.3%) |

Checks overlap, so rows don't add up. Two other traps: DOF codes Manhattan as `1` and PLUTO as `MN`, and PLUTO stores BBL as a float string. Both fail silently on a naive join. After fixing them, 96% of usable sales match a PLUTO lot. Full table in `reports/data_quality.md`.

## Comps baseline

Predicted $/sqft = median of valid sales in the same neighborhood and asset class over the prior 12 months (min 5), falling back to the asset class across Manhattan. Trained on 2016-2024, scored on 766 sales from 2025.

| | median abs % error | within 10% | within 20% |
|---|---:|---:|---:|
| all-history median per asset class | 59.5% | 9.1% | 18.5% |
| comps | 45.8% | 9.9% | 22.7% |

Comps ignore building age, size and quality. Next step is a gradient boosted model on the PLUTO attributes.

## Layout

```
cresignal/          dataset.py, clean.py, modeling/, pipeline.py
data/raw/           API downloads (not committed)
data/interim/       cleaned sales (not committed)
data/processed/     valuation_signal.json
reports/            data_quality.md, baseline.json
notebooks/          exploration
```

Sources: NYC DOF Citywide Annualized Sales (`w2pb-icbu`), MapPLUTO (`64uk-42ks`). Not investment advice.
