#!/bin/bash
# Full IOI Experiment Runner

set -e

echo "=================================="
echo "IOI Experiment: Mamba vs Transformer"
echo "=================================="

# Create directories
mkdir -p checkpoints results

echo ""
echo "Step 1: Testing dataset generation..."
python data_ioi.py

echo ""
echo "Step 2: Testing model architectures..."
python models.py

echo ""
echo "Step 3: Training models..."
echo "(This may take a while, targeting logit difference > 3.0)"
python train_ioi.py

echo ""
echo "Step 4: Running interpretability analysis..."
python analyze_ioi.py

echo ""
echo "=================================="
echo "Experiment complete!"
echo "=================================="
echo ""
echo "Results saved to:"
echo "  - checkpoints/ (trained models)"
echo "  - results/ (visualizations)"
echo "  - training_curves.png"
echo ""
