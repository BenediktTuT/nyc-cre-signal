# nyc-cre-signal

Signals for Manhattan commercial real estate built only from public NYC data. The end goal is one view of where pricing is running ahead of or behind the market, by neighborhood and asset class.

First piece: valuation. DOF sales 2016-2025 joined to PLUTO lot data, a sales validation pass, a comps baseline and a gradient boosted model, scored the way assessors score valuation models.

## Results (2025 holdout)

Trained on 2016-2023, model size picked on 2024, refit on 2016-2024, scored on 627 market sales from 2025. The $100/sqft floor below was set after a first look at 2025, so this isn't a fully blind test.

| model | median abs % error | within 10% | within 20% | median ratio | COD | PRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all-history median per asset class | 46.9% | 10.8% | 22.2% | | | |
| comps (12-month neighborhood median) | 34.2% | 13.1% | 29.8% | 0.98 | 59.8 | 1.22 |
| gradient boosting | **28.4%** | 18.2% | 38.0% | 0.96 | 45.4 | 1.28 |
| gradient boosting + assessed value | 26.7% | 20.3% | 39.4% | 0.96 | 42.3 | 1.22 |

Ratio = predicted / sale price. COD (coefficient of dispersion) is the spread of ratios around the median, in %. PRD above 1.00 means cheaper buildings get valued relatively higher than expensive ones. The assessor standard asks for a median ratio within 0.90-1.10 and a PRD close to 1.00; the dispersion here is far wider than assessment-grade. Public records alone don't get there: there's no rent, occupancy or lease data in them.

By asset class, median abs % error:

| asset class | n | comps | gbm |
| --- | ---: | ---: | ---: |
| multifamily | 256 | 38.7% | 30.8% |
| one-to-three family | 218 | 27.6% | 22.8% |
| office | 66 | 33.7% | 27.3% |
| retail | 40 | 48.5% | 39.5% |

The assessed value run is reported separately on purpose. PLUTO carries the current assessment roll, which postdates most training sales, so it partly leaks the answer.

## What drives the prediction

![drivers](reports/figures/drivers.png)

Grouped Shapley values over the 2025 test sales: for each sale, how far each group of features moves the predicted $/sqft away from the average prediction. Computed exactly over the 6 groups against a background of 50 training sales.

## Sales validation

Most Manhattan sale records can't be used to price a building per square foot:

| | rows |
| --- | ---: |
| sale records 2016-2025 | 185,836 |
| no gross sqft (condo / co-op units) | 160,187 |
| price at or under $10k (deed transfers) | 39,449 |
| portfolio sales (one price on several lots) | 13,442 |
| under $100/sqft (partial interests, wrong sqft) | 1,752 |
| usable for $/sqft | 11,815 (6.4%) |

Checks overlap, so rows don't add up. The $10k floor alone misses a lot. 12% of the sales that passed it were below $100/sqft, down to $3/sqft, such as a 185,000 sqft office building recorded at $1.1M. Outlier cutoffs are fit on pre-2025 sales only. Full table in `reports/data_quality.md`.

## Limitations

- No income data. Commercial value is mostly income, so this is a ceiling on what public records can do.
- PLUTO is a current snapshot: building area, floors and use mix may describe the building after the sale. Alterations after the sale date are dropped.
- Small classes (hotel, industrial) have under 20 test sales each.

## Setup

```bash
cp .env.example .env          # NYC Open Data app token, optional but avoids throttling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make baseline                 # download, clean, comps baseline, signal
make model                    # gradient boosting, ratio study, drivers
make test
```

## Layout

```
cresignal/              dataset.py, clean.py, pipeline.py
cresignal/modeling/     baseline.py, features.py, gbm.py, metrics.py, explain.py
data/raw/               API downloads (not committed)
data/interim/           cleaned sales, test predictions (not committed)
data/processed/         valuation_signal.json
reports/                data_quality.md, baseline.json, model.json, drivers.json, figures/
notebooks/              exploration
```

Sources: NYC DOF Citywide Annualized Sales (`w2pb-icbu`), MapPLUTO (`64uk-42ks`). Ratio statistics follow the IAAO Standard on Ratio Studies. Not investment advice.
