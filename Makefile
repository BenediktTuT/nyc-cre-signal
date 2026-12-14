PY ?= .venv/bin/python

.PHONY: data baseline model test

data:
	$(PY) -m cresignal.dataset

baseline:
	$(PY) -m cresignal.pipeline

model:
	$(PY) -m cresignal.modeling.gbm

test:
	$(PY) -m unittest discover -s tests
