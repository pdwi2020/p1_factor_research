.PHONY: install test lint download french panel panel-long splits survivorship baseline research reproduce clean

PYTHON ?= python3
P1_CONFIG ?= configs/p1_config.yaml
P1_DATA_DIR ?= $(CURDIR)/data
P1_RESULTS_DIR ?= $(CURDIR)/results
PANEL_DIR ?= $(P1_DATA_DIR)/panel_russell3000
PANEL_CACHE_DIR ?= $(P1_DATA_DIR)/market_data/p1_smoke
PUBLISHED_DIR ?= $(P1_RESULTS_DIR)/published
PANEL_SOURCE ?= iwv
PANEL_START ?= 2024-04-19
PANEL_END ?= 2026-04-17
PANEL_LONG_DIR ?= $(P1_DATA_DIR)/panel_r3000_2007
PANEL_LONG_CACHE_DIR ?= $(P1_DATA_DIR)/cache/yfinance
PANEL_LONG_START ?= 2007-01-01
PANEL_LONG_END ?= 2026-04-17
# Optional: a saved universe file, and OFFLINE=1 to build only from cached bars.
PANEL_LONG_UNIVERSE ?=
OFFLINE ?=
FRENCH_DIR ?= $(P1_DATA_DIR)/french
SPLITS_DIR ?= $(P1_DATA_DIR)/splits
RESEARCH_CONFIG ?= configs/momentum_study.yaml

export PYTHONPATH := $(CURDIR)/src
export P1_DATA_DIR
export P1_RESULTS_DIR

install:
	$(PYTHON) -m pip install -e '.[dev]'

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

download:
	$(PYTHON) -m p1.data_loader $(P1_CONFIG)

french:
	$(PYTHON) -m p1.french_data --out-dir "$(FRENCH_DIR)"

panel:
	$(PYTHON) -m p1.run_russell_factor_panel \
		--source $(PANEL_SOURCE) \
		--start $(PANEL_START) \
		--end $(PANEL_END) \
		--cache-dir "$(PANEL_CACHE_DIR)" \
		--out-dir "$(PANEL_DIR)" \
		--resume

panel-long:
	$(PYTHON) -m p1.run_russell_factor_panel \
		--source iwv \
		--start $(PANEL_LONG_START) \
		--end $(PANEL_LONG_END) \
		--cache-dir "$(PANEL_LONG_CACHE_DIR)" \
		--out-dir "$(PANEL_LONG_DIR)" \
		--strict-universe \
		--resume \
		$(if $(PANEL_LONG_UNIVERSE),--universe-csv "$(PANEL_LONG_UNIVERSE)") \
		$(if $(OFFLINE),--offline)

splits:
	$(PYTHON) -m p1.splits \
		--panel-dir "$(PANEL_LONG_DIR)" \
		--out-dir "$(SPLITS_DIR)"

survivorship:
	$(PYTHON) -m p1.survivorship_bound \
		--panel-dir "$(PANEL_LONG_DIR)" \
		--french-dir "$(FRENCH_DIR)" \
		--out-dir "$(PUBLISHED_DIR)"

baseline:
	$(PYTHON) -m p1.run_barra_capacity_report \
		--panel-dir "$(PANEL_DIR)" \
		--universe-csv "$(PANEL_DIR)/universe.csv" \
		--out-dir "$(PUBLISHED_DIR)/baseline_2024_2026" \
		--start $(PANEL_START) \
		--end $(PANEL_END)

research:
	$(PYTHON) -m p1.momentum_study \
		--panel-dir "$(PANEL_LONG_DIR)" \
		--french-dir "$(FRENCH_DIR)" \
		--out-dir "$(PUBLISHED_DIR)" \
		--config "$(RESEARCH_CONFIG)"

reproduce: survivorship research

clean:
	rm -rf .coverage .pytest_cache .ruff_cache build dist htmlcov
	find src tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	find src -maxdepth 1 -type d -name '*.egg-info' -prune -exec rm -rf {} +
