# Next Steps: Running the IOI Experiment

## ✅ What's Complete

The full IOI interpretability experiment framework has been built and committed to git:

- **Dataset Generator**: Synthetic IOI task with 10K training / 2K test examples
- **Models**: Pure PyTorch Mamba and Transformer implementations (d=64, 2 layers)
- **Training**: Script with Logit Difference metric (target > 3.0)
- **Analysis**: Implicit attention computation and ablation experiments
- **Documentation**: Complete guides, README, and templates
- **Automation**: Bash script and Makefile for easy execution

**Branch**: `claude/ioi-mamba-transformers-014bv3ss9nXbqUcjMJqRRo5P`
**Commit**: `a073a92` - "Add IOI interpretability experiment: Mamba vs Transformer"

## 🔄 Currently In Progress

**PyTorch Installation**: The system is currently installing PyTorch (large package, ~800MB). This may take 10-15 minutes.

## ▶️ To Run the Experiment

Once PyTorch installation completes, you can run the experiment:

### Option 1: Full Pipeline (Recommended)

```bash
cd mamba_vs_transformer_interp
bash run_experiment.sh
```

This will:
1. Test the dataset generation
2. Test the model architectures
3. Train both Mamba and Transformer until logit difference > 3.0
4. Run interpretability analysis with visualizations

### Option 2: Using Makefile

```bash
cd mamba_vs_transformer_interp
make all
```

Or step by step:
```bash
make test      # Verify code works
make train     # Train models (30-60 min on CPU, 5-10 min on GPU)
make analyze   # Run interpretability analysis
```

### Option 3: Manual Execution

```bash
cd mamba_vs_transformer_interp

# Test
python3 data_ioi.py
python3 models.py

# Train
python3 train_ioi.py

# Analyze
python3 analyze_ioi.py
```

## 📊 Expected Outputs

After running the experiment, you'll have:

### Checkpoints
```
checkpoints/
├── mamba_best.pt           # Best Mamba checkpoint
├── mamba_final.pt          # Final Mamba checkpoint
├── transformer_best.pt     # Best Transformer checkpoint
└── transformer_final.pt    # Final Transformer checkpoint
```

### Visualizations
```
results/
├── transformer_attention.png       # Transformer attention heatmaps (all heads)
└── mamba_implicit_attention.png    # Mamba implicit attention heatmaps (both layers)

training_curves.png                 # Training progress (loss, accuracy, logit diff)
```

### Analysis Results

The `analyze_ioi.py` script will print:

- **Transformer**: Which head is the "Name Mover Head" (high attention to IO position)
- **Mamba**: Average implicit attention to IO position
- **Ablation**: Performance drop when IO attention is removed
- **Comparison**: Whether Mamba shows localized or diffuse attention

## 🔬 Interpreting Results

### Scenario A: Mamba Shows Sharp IO Attention

If the Mamba implicit attention heatmap has a **bright spot at the indirect object position** (similar to Transformer):

**Conclusion**: Supports Ali et al.'s "Illusion of State" hypothesis. Mamba is essentially doing attention through its state matrices.

### Scenario B: Mamba Shows Diffuse Attention

If the Mamba implicit attention is **spread across many positions** (unlike Transformer):

**Conclusion**: Mamba uses state in a fundamentally different way. Information is distributed, not localized.

### Scenario C: Mixed Results

Different patterns in different layers, or attention to different positions.

**Conclusion**: Nuanced story - Mamba may use hybrid mechanisms.

## ⏱️ Expected Runtime

- **Dataset generation**: < 1 second
- **Model testing**: < 5 seconds
- **Training** (both models):
  - CPU: 30-60 minutes
  - GPU: 5-10 minutes
- **Analysis**: 2-5 minutes

**Total**: ~1 hour on CPU, ~15 minutes on GPU

## 📝 Creating Results Report

After analysis completes, you can create the final report:

1. Copy `ioi_results_template.md` to `ioi_results.md`
2. Fill in the placeholders with actual numbers from the output
3. The template has sections for:
   - Performance metrics
   - Attention patterns
   - Ablation results
   - Conclusions

## 🐛 Troubleshooting

### If PyTorch installation fails:

```bash
# Try installing CPU-only version
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Or CUDA version (if GPU available)
pip3 install torch torchvision torchaudio
```

### If training is too slow:

Reduce the dataset size in `train_ioi.py`:
```python
TRAIN_SIZE = 1000   # Instead of 10000
TEST_SIZE = 200     # Instead of 2000
```

### If memory issues:

Reduce batch size in `train_ioi.py`:
```python
BATCH_SIZE = 32     # Instead of 64
```

## 🚀 Future Extensions

Once the basic experiment works, you can:

1. **Scale up**: Increase d_model to 128 or 256
2. **More templates**: Add complexity to IOI task
3. **Layer 0 analysis**: Look for "duplicate token head"
4. **Other tasks**: Induction heads, greater-than, etc.
5. **Mamba-2**: Test newer SSM architectures
6. **Full ablation**: Modify SSM scan for proper Mamba ablation

## 📚 Key Files to Review

- `EXPERIMENT_GUIDE.md`: Detailed methodology and hypotheses
- `EXPERIMENT_SUMMARY.md`: Complete code documentation
- `README.md`: Project overview
- `analyze_ioi.py`: The core interpretability analysis (implicit attention formula)

## ✨ The Research Question

**Does Mamba solve IOI using localized attention-like mechanisms (illusion of state), or through diffuse state representations (genuine state)?**

This experiment will provide empirical evidence to answer this question for a well-understood interpretability task.

## 📊 Sharing Results

Once you have results:

1. The visualizations make excellent figures
2. The logit difference metric provides quantitative comparison
3. The ablation experiments test mechanistic understanding
4. Consider sharing findings with the interpretability community

## 🎯 Success Criteria

The experiment is successful if you can definitively answer whether Mamba's implicit attention on IOI is:

- **Localized** (peaked at IO position) → Supports "illusion of state"
- **Diffuse** (spread across positions) → Genuinely different from attention
- **Mixed** → Opens new research questions

Any answer is scientifically interesting!

---

**Next Action**: Wait for PyTorch installation to complete, then run the experiment.

**Status**: Code ready ✅ | Dependencies installing ⏳ | Ready to execute 🚀
