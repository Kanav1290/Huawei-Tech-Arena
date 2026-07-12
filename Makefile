.PHONY: help venv setup stats preprocess train evaluate clean

# Default variables
PYTHON = python3
VENV = .venv
VENV_BIN = $(VENV)/bin

help:
	@echo "Huawei Tech Arena 2026 - Team Pipeline"
	@echo "--------------------------------------"
	@echo "Workflow for new teammates:"
	@echo "  1. Drop the raw 'data' folder into the root directory."
	@echo "  2. Run 'make venv' to create the virtual environment."
	@echo "  3. Run 'make setup' to install dependencies and compile CUDA ops."
	@echo "  4. Run 'make preprocess' to prep the data."
	@echo "  5. Run 'make train' to start training."
	@echo "--------------------------------------"

venv:
	$(PYTHON) -m venv $(VENV)
	@echo "Virtual environment created. Run 'source $(VENV)/bin/activate' to activate it."

setup:
	$(VENV_BIN)/pip install --upgrade pip
	$(VENV_BIN)/pip install -r requirements.txt
	@echo "NOTE: If pointnet2_ops fails, you may need to manually compile it using 'python setup.py install' inside its directory."

stats:
	$(VENV_BIN)/python src/stats.py

preprocess:
	$(VENV_BIN)/python src/preprocess.py --n_sample 32768 --pad 5

train:
	$(VENV_BIN)/python src/train.py --epochs 200 --batch_size 6 --lr 1e-3

evaluate:
	$(VENV_BIN)/python src/evaluate.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete