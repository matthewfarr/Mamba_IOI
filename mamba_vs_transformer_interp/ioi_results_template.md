# IOI Experiment Results: Mamba vs Transformer

## Executive Summary

This report presents a comparative interpretability analysis of Mamba and Transformer models on the Indirect Object Identification (IOI) task, following the methodology of Ali et al. (2024).

**Key Question**: Does Mamba solve IOI through localized attention-like mechanisms, or through diffuse state representations?

## Task Overview

### The IOI Task

Models must predict the indirect object in sentences like:
- **ABB**: "Then Alice and Bob went to the park. **Bob** gave a drink to **[Alice]**"
- **BAB**: "Then Alice and Bob went to the park. **Alice** gave a drink to **[Bob]**"

The answer is always the name that appeared first in the first clause (but is not the subject of the second clause).

### Dataset Statistics

- **Training Examples**: 10,000
- **Test Examples**: 2,000
- **Vocabulary Size**: 110 (100 names + 10 special tokens)
- **Sequence Length**: 13 tokens

## Model Architectures

Both models use identical capacity constraints:

| Parameter | Value |
|-----------|-------|
| d_model   | 64    |
| Layers    | 2     |
| Heads (Transformer) | 4 |
| State Size (Mamba) | 16 |
| Total Params (Mamba) | ~XX,XXX |
| Total Params (Transformer) | ~XX,XXX |

## Training Results

### Performance Metrics

| Model | Final Train Acc | Final Test Acc | Final Logit Diff | Epochs to Target |
|-------|----------------|----------------|------------------|------------------|
| **Mamba** | X.XX% | X.XX% | X.XX | XX |
| **Transformer** | X.XX% | X.XX% | X.XX | XX |

### Training Curves

*See `training_curves.png` for full visualization*

**Key Observations**:
- Both models reached the target logit difference of 3.0
- [Which model converged faster?]
- [Any notable differences in training dynamics?]

## Interpretability Analysis

### Transformer: Name Mover Head

**Identified Head**: Layer X, Head Y

**Attention Statistics**:
- Average attention from final position to IO position: **X.XXXX**
- Attention to subject position: **X.XXXX**
- Attention to other positions: **X.XXXX**

**Attention Heatmap**:

*See `results/transformer_attention.png`*

**Key Observations**:
- The Name Mover Head shows [strong/weak/moderate] attention to the IO position
- [Describe pattern: Is it a clear peak? Are there other positions attended to?]
- [Does this match the expected IOI circuit from Wang et al.?]

### Mamba: Implicit Attention Analysis

**Implicit Attention Formula** (from Ali et al. 2024):
```
Attn[T, j] = C_T * (∏_{k=j+1}^{T} A_k) * B_j
```

**Layer 1 Statistics**:
- Average implicit attention from final position to IO position: **X.XXXXXX**
- Attention to subject position: **X.XXXXXX**
- Attention pattern: [Describe: Peaked vs. Diffuse]

**Implicit Attention Heatmap**:

*See `results/mamba_implicit_attention.png`*

**Key Observations**:
- Layer 0: [Describe pattern]
- Layer 1: [Describe pattern]
- [Does Mamba show a clear "spike" at the IO position like Transformers?]
- [Or is the attention diffuse across multiple positions?]

### Comparative Analysis

#### Attention Comparison

| Metric | Transformer (Head X.Y) | Mamba (Layer 1) |
|--------|----------------------|-----------------|
| IO Attention | X.XXXX | X.XXXXXX |
| Subject Attention | X.XXXX | X.XXXXXX |
| Attention Sharpness | [High/Med/Low] | [High/Med/Low] |

#### Visualization Comparison

[Side-by-side comparison of heatmaps]

**Interpretation**:
- [Are the patterns similar or different?]
- [Does Mamba show attention-like behavior?]
- [If yes: This supports the "illusion of state" hypothesis]
- [If no: This suggests fundamentally different computation]

## Ablation Experiments

### Transformer Ablation

**Method**: Zero out attention to IO position in the Name Mover Head

**Results**:
- Baseline Logit Difference: **X.XXXX**
- Ablated Logit Difference: **X.XXXX**
- **Performance Drop**: **X.XXXX** (X% decrease)

**Interpretation**:
- [Is the drop severe? This indicates importance of the circuit]
- [Does the model still perform above chance?]

### Mamba Ablation

**Method**: Zero out B vector at IO position (simplified)

**Results**:
- Baseline Logit Difference: **X.XXXX**
- Ablated Logit Difference: **Not fully implemented**

**Note**: Full Mamba ablation requires modifying the SSM scan operation. This is left for future work.

## Conclusions

### Main Findings

1. **Performance**: [Which model performed better on IOI? By how much?]

2. **Interpretability**:
   - Transformer: [Clear/Unclear] Name Mover Head identified
   - Mamba: [Does/Does not] show localized implicit attention

3. **Mechanistic Similarity**:
   - [Do both models solve the task using similar circuits?]
   - [Or do they use fundamentally different strategies?]

### The "Illusion of State" Hypothesis

Ali et al. (2024) proposed that Mamba's state might be an "illusion" - that computation is actually localized to specific positions (like attention) rather than truly stateful.

**Our Evidence**:
- [Supporting]: [List evidence that Mamba behaves like attention]
- [Against]: [List evidence of diffuse, non-attention-like computation]

**Conclusion**: [State your conclusion based on the data]

### Limitations

1. **Model Size**: Very small models (d=64, 2 layers) may not reflect behavior at scale
2. **Task Simplicity**: Simplified IOI with only 100 names
3. **Ablation**: Mamba ablation not fully implemented
4. **Implicit Attention**: Simplified computation (averaged over d_inner)

### Future Work

1. Scale up to larger models (d=256, 6 layers)
2. Test on full IOI dataset with more complex templates
3. Implement full Mamba ablation by modifying SSM scan
4. Analyze Layer 0 for "duplicate token head" (as in Wang et al.)
5. Test on other tasks requiring long-range dependencies

## Appendix

### Code Structure

```
mamba_vs_transformer_interp/
├── data_ioi.py           # Dataset generation
├── models.py             # Model implementations
├── train_ioi.py          # Training loop
├── analyze_ioi.py        # Interpretability analysis
├── run_experiment.sh     # Full experiment runner
├── requirements.txt      # Dependencies
└── README.md            # Documentation
```

### Reproducibility

All code is deterministic with fixed random seeds:
- Training data: seed=42
- Test data: seed=12345
- Model initialization: PyTorch default

To reproduce:
```bash
bash run_experiment.sh
```

### References

1. Wang, K., et al. (2022). "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small"
2. Ali, A., et al. (2024). "The Illusion of State in State-Space Models"
3. Gu, A., & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
