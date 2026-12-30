# nyc-cre-signal

Signals for Manhattan commercial real estate built only from public NYC data. The end goal is one view of where pricing is running ahead of or behind the market, by neighborhood and asset class.

First piece: valuation. DOF sales 2016-2025 joined to PLUTO lot data, a sales validation pass, a comps baseline and a gradient boosted model, scored the way assessors score valuation models.

## Results (2025 holdout)

Trained on 2016-2023, model size picked on 2024, refit on 2016-2024, scored on 623 building sales from 2025. The $100/sqft floor below was set after a first look at 2025, so this isn't a fully blind test.

| model | median abs % error | within 10% | within 20% | median ratio | COD | PRD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all-history median per asset class | 47.3% | 10.9% | 22.5% | | | |
| comps (12-month neighborhood median) | 33.5% | 13.2% | 29.9% | 0.98 | 59.7 | 1.22 |
| gradient boosting | **28.2%** | 19.9% | 36.9% | 0.99 | 45.1 | 1.25 |
| gradient boosting + assessed value | 26.6% | 18.9% | 40.4% | 1.00 | 41.9 | 1.19 |

Ratio = predicted / sale price. COD (coefficient of dispersion) is the spread of ratios around the median, in %. PRD above 1.00 means cheaper buildings get valued relatively higher than expensive ones. The assessor standard asks for a median ratio within 0.90-1.10 and a PRD close to 1.00; the dispersion here is far wider than assessment-grade. Public records alone don't get there: there's no rent, occupancy or lease data in them.

By asset class, median abs % error:

| asset class | n | comps | gbm |
| --- | ---: | ---: | ---: |
| multifamily | 256 | 38.7% | 28.9% |
| one-to-three family | 218 | 27.6% | 23.6% |
| office | 66 | 33.7% | 32.0% |
| retail | 40 | 48.5% | 30.8% |

The assessed value run is reported separately on purpose. PLUTO carries the current assessment roll, which postdates most training sales, so it partly leaks the answer.

## What drives the prediction

![drivers](reports/figures/drivers.png)

Grouped Shapley values over the 2025 test sales: for each sale, how far each group of features moves the predicted $/sqft away from the average prediction. Computed exactly over the 6 groups against a background of 50 training sales.

## Does the neighborhood signal predict anything?

`valuation_signal.json` says where last year's sales cleared against their trailing comps. That describes the past year. As a forecast it's close to useless: over 2017-2024 the rank correlation with the next year's price change is 0.12 (95% interval 0.01 to 0.21).

The obvious way to test it gives 0.33, and most of that is an artifact. An unlucky low year scores as "below comps" and makes the next year look like a recovery. `backtest.py` splits each year's sales in half, scores one half and measures the change from the other, so the same luck can't show up on both sides.

## Sales validation

Most Manhattan sale records can't be used to price a building per square foot:

| | rows |
| --- | ---: |
| sale records 2016-2025 | 185,836 |
| no gross sqft (condo / co-op units) | 160,187 |
| price at or under $10k (deed transfers) | 39,449 |
| portfolio sales (one price on several lots) | 13,442 |
| condo units with sqft | 5,284 |
| under $100/sqft (partial interests, wrong sqft) | 1,702 |
| usable for $/sqft | 6,687 (3.6%) |

Checks overlap, so rows don't add up. The $10k floor alone misses a lot. 20% of the building sales that passed it were below $100/sqft, some under $10, such as a 185,000 sqft office building recorded at $1.1M. The 2018 file is the only one that lists sqft for most condo units, so without a separate check about 4,700 single apartments from that one year end up in the training data and make recent comps look far more useful than they are. Outlier cutoffs are fit on pre-2025 sales only. Full table in `reports/data_quality.md`.

## Rent yield

Second piece: what would a rental building earn if every apartment paid the asking rent, next to the 10-year Treasury? The yield is the area's median asking rent times 12, over the sale price per apartment. It covers buildings with at least 4 apartments and no shops, in the areas where DOF and StreetEasy neighborhoods line up: 1,646 sales since 2016. The current figures below use December 2025 rents, sales from 2024 and 2025, and a Treasury rate of 4.14%.

On paper it looks far too good: 5% in Greenwich Village, 16% to 19% from Central Harlem up to Washington Heights. A large part of that isn't income anyone collects:

| 2016-2025 | sales | median paper yield |
| --- | ---: | ---: |
| 6+ apartments, built before 1974 | 1,277 | 10.8% |
| 4-5 apartments | 334 | 5.0% |

The first group is the type that is usually rent-stabilized, the second mostly isn't. In the same area and year and at the same apartment size, the first shows a paper yield 64% higher (95% interval 52% to 77%). The jump sits right at the sixth apartment, where stabilization starts: buildings with 6 to 10 units show 9.7%. Stabilized tenants pay less than the asking rent, buyers know that, and the lower price turns into a yield that doesn't exist. The records don't say which apartments are stabilized, so building age and size stand in for it.

**Forecasting rents.** Median error of a 12-month forecast, all areas and starting months:

| | 2012-2021 | 2022-2025 |
| --- | ---: | ---: |
| no change | 5.5% | 4.9% |
| half of last year's change again | 6.5% | 5.6% |
| Manhattan's last-year change | 6.3% | 7.4% |
| last year's change again | 8.3% | 7.8% |

Assuming nothing changes beats every trend rule, so the yields use the current rent and no forecast.

**As a signal.** Areas with a high paper yield don't see faster price growth the year after: rank correlation 0.00 (95% interval -0.14 to 0.17). With the same sales on both sides it reads 0.46, the same trap as above. That is why this isn't combined with the valuation signal into one score.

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
make backtest                 # signal vs next-year prices
make rents                    # says which two files to download by hand
make yield                    # rent yields, forecast rules, yield as a signal
make export                   # dashboard.json and city.bin for the web page
make test
```

## Layout

```
cresignal/              dataset.py, clean.py, pipeline.py, city.py, export.py
cresignal/modeling/     baseline.py, features.py, gbm.py, metrics.py, explain.py, backtest.py, rent_yield.py
data/raw/               API downloads (not committed)
data/interim/           cleaned sales, test predictions (not committed)
data/processed/         valuation_signal.json, dashboard.json, city.bin
reports/                data_quality.md, baseline.json, model.json, drivers.json, backtest.json, rent_yield.json, figures/
notebooks/              exploration
```

Sources: NYC DOF Citywide Annualized Sales (`w2pb-icbu`), MapPLUTO (`64uk-42ks`), [StreetEasy Data Dashboard](https://streeteasy.com/blog/data-dashboard/) (median asking rent, downloaded by hand and not redistributed here, Data Provided by Zillow Group), Board of Governors of the Federal Reserve System, 10-year Treasury yield, retrieved from [FRED](https://fred.stlouisfed.org/series/DGS10) (`DGS10`). Ratio statistics follow the IAAO Standard on Ratio Studies. Not investment advice.

The MIT license covers the code. The data belongs to its sources and comes with their terms.
