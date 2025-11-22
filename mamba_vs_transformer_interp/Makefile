.PHONY: install test train analyze clean all

# Install dependencies
install:
	pip3 install -r requirements.txt

# Test dataset and models
test:
	python3 data_ioi.py
	python3 models.py

# Train both models
train:
	python3 train_ioi.py

# Run interpretability analysis
analyze:
	python3 analyze_ioi.py

# Run full experiment
all: test train analyze
	@echo "Experiment complete!"
	@echo "Check results/ directory for visualizations"

# Clean generated files
clean:
	rm -rf checkpoints/ results/ *.png
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Quick start
quickstart:
	@echo "IOI Experiment Quick Start"
	@echo "=========================="
	@echo "1. make install - Install dependencies"
	@echo "2. make test    - Test code"
	@echo "3. make train   - Train models"
	@echo "4. make analyze - Run analysis"
	@echo "Or just: make all"
