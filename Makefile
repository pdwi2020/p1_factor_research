.PHONY: install download run backtest test notebook clean

SHARED_VENV = /Volumes/Crucial\ X9/alpha_engine/.venv
PYTHON = $(SHARED_VENV)/bin/python
PIP = $(SHARED_VENV)/bin/pip
PYTEST = $(SHARED_VENV)/bin/pytest
P1_CONFIG ?= configs/p1_config.yaml

export PYTHONPATH := $(CURDIR)/src

install:
	$(PIP) install -r requirements.txt

download:
	$(PYTHON) -m p1.data_loader $(P1_CONFIG)

run:
	$(PYTHON) -m p1.pipeline $(P1_CONFIG)

backtest: run

test:
	$(PYTEST) tests/ -v --cov=src/p1 --cov-report=term-missing

notebook:
	$(PYTHON) -m jupyter notebook

clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov build dist src/*.egg-info
