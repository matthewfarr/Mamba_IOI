# Indirect Object Identification (IOI) in Mamba vs Transformers

## Overview

This experiment implements a comparative interpretability study between Mamba and Transformer models on the Indirect Object Identification (IOI) task, inspired by Wang et al. (2022).

## Task Description

The IOI task requires models to identify the indirect object in sentences like:
- **ABB Template**: "Then Alice and Bob went to the park. Bob gave a drink to [Alice]"
- **BAB Template**: "Then Alice and Bob went to the park. Alice gave a drink to [Bob]"

The model must predict the correct name (the indirect object) at the final position.

## Architecture

Both models are intentionally small to force interpretable circuits:

- **Vocabulary**: 100 names + 10 special tokens = 110 total
- **Model Dimension**: 64
- **Layers**: 2 (hypothesis: Layer 0 detects repetition, Layer 1 moves the name)
- **Mamba State Size**: 16
- **Transformer Heads**: 4

## Files

- `data_ioi.py`: Synthetic IOI dataset generator
- `models.py`: Pure PyTorch implementations of Mamba and Transformer
- `train_ioi.py`: Training script with Logit Difference metric
- `analyze_ioi.py`: Interpretability analysis (attention patterns, implicit attention, ablations)
- `requirements.txt`: Python dependencies

## Key Metrics

### Logit Difference

We don't just measure accuracy. The critical metric is:

```
Logit Difference = Logit(Correct Name) - Logit(Incorrect Name)
```

Training stops when this exceeds 3.0 (very confident predictions).

## Analysis Methods

### Transformer Analysis

1. **Attention Pattern Visualization**: Plot attention weights from all heads
2. **Name Mover Head Identification**: Find which head attends most to the indirect object position
3. **Ablation**: Zero out attention to IO position and measure performance drop

### Mamba Analysis (Following Ali et al. 2024)

1. **Implicit Attention Matrix**: Compute the attention-like scores:
   ```
   Attn[T, j] = C_T * (∏_{k=j+1}^{T} A_k) * B_j
   ```

2. **IO Attention Analysis**: Measure if Mamba "looks back" at the indirect object position

3. **Ablation**: Zero out B vector at IO position (simplified)

## Research Question

**Does Mamba solve IOI with localized implicit attention (like Transformers), or through diffuse state representations?**

If Mamba shows a sharp peak in implicit attention at the IO position, it suggests attention-like mechanisms. If the implicit attention is diffuse, it suggests fundamentally different computation.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Train models
python train_ioi.py

# Run analysis
python analyze_ioi.py
```

## Expected Outputs

- `checkpoints/`: Trained model weights
- `results/`: Attention heatmaps and visualizations
- `training_curves.png`: Training progress
- `ioi_results.md`: Full analysis report

## References

- Wang et al. (2022): "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small"
- Ali et al. (2024): "The Illusion of State in State-Space Models"
- Gu & Dao (2023): "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
