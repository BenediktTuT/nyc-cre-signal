PY ?= .venv/bin/python

.PHONY: data baseline model backtest export test

data:
	$(PY) -m cresignal.dataset

baseline:
	$(PY) -m cresignal.pipeline

model:
	$(PY) -m cresignal.modeling.gbm

backtest:
	$(PY) -m cresignal.modeling.backtest

export:
	$(PY) -m cresignal.export

test:
	$(PY) -m unittest discover -s tests
rents: ; $(PY) -m cresignal.dataset rents
yield: ; $(PY) -m cresignal.modeling.rent_yield