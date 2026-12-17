# TERD-YOLO common tasks.
PY ?= python

.PHONY: install demo demo-full test weights data-synthetic experiments tables figures benchmark clean

install:
	$(PY) -m pip install -e ".[dev]"

demo:
	bash run_demo.sh

demo-full:
	bash run_demo.sh full

test:
	$(PY) -m pytest -q

weights:
	$(PY) scripts/convert_yolov5_weights.py --download yolov5n yolov5s yolov3-tiny

data-synthetic:
	$(PY) scripts/prepare_data.py synthetic --force

experiments:
	$(PY) scripts/run_experiments.py --group all

tables:
	$(PY) scripts/make_tables.py

figures:
	$(PY) scripts/plot_fig4_tradeoff.py
	$(PY) scripts/plot_fig5_size_ap.py
	$(PY) scripts/plot_fig6_per_class.py
	$(PY) scripts/plot_figS1_losses.py

benchmark:
	$(PY) scripts/benchmark.py

clean:
	rm -rf outputs/demo outputs/runs outputs/tables outputs/figures data/synthetic/images data/synthetic/labels
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
