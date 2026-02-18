PY ?= python
SHELL := /bin/bash
.DEFAULT_GOAL := all

CONFIG ?= configs/full.yaml
PYTHONPATH := src

.PHONY: setup data train eval report all clean

setup:
	$(PY) -m pip install --upgrade pip setuptools wheel
	$(PY) -m pip install -r requirements.txt

data:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m msmarco_hybrid.cli --config $(CONFIG) data

train: data
	PYTHONPATH=$(PYTHONPATH) $(PY) -m msmarco_hybrid.cli --config $(CONFIG) train

eval: train
	PYTHONPATH=$(PYTHONPATH) $(PY) -m msmarco_hybrid.cli --config $(CONFIG) eval

report: eval
	PYTHONPATH=$(PYTHONPATH) $(PY) -m msmarco_hybrid.cli --config $(CONFIG) report

all: report

clean:
	rm -rf artifacts data .tmp
