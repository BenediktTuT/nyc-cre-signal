PY ?= .venv/bin/python

.PHONY: data baseline test

data:
	$(PY) -m cresignal.dataset

baseline:
	$(PY) -m cresignal.pipeline

test:
	$(PY) -m unittest discover -s tests
