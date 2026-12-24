PYTHON := .venv/bin/python
export PYTHONPATH := $(CURDIR)/src
export TORCH_HOME := $(CURDIR)/.cache/torch
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export SSL_CERT_FILE ?= /etc/ssl/cert.pem

.PHONY: setup test restore replay download train evaluate report status
setup:
	bash scripts/setup.sh
test:
	$(PYTHON) -m pytest -q
restore:
	$(PYTHON) scripts/restore_artifacts.py
replay:
	$(PYTHON) scripts/restore_artifacts.py --results
	$(PYTHON) scripts/summarize_formal.py --recorded --runs-root recorded_runs --skip-images
download:
	$(PYTHON) scripts/download_full.py
train:
	$(PYTHON) scripts/reproduce_train.py
evaluate:
	$(PYTHON) scripts/evaluate_formal.py --report-dir reports/reproduced
report:
	$(PYTHON) scripts/summarize_formal.py --out reports/reproduced
status:
	$(PYTHON) scripts/status_full.py
