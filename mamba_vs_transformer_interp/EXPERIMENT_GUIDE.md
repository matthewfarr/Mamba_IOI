# IOI Experiment Guide

## Background

This experiment implements a critical test of the "Illusion of State" hypothesis proposed by Ali et al. (2024).

### The Central Question

State-Space Models like Mamba maintain a hidden state that evolves over time. But does this state actually encode distributed information across the sequence, or is it just an "illusion" - a different way of implementing localized attention-like mechanisms?

### Why IOI?

The Indirect Object Identification task is perfect for this test because:

1. **Well-understood circuit**: Wang et al. (2022) mapped out the exact attention heads used by GPT-2
2. **Requires looking back**: The model must attend to a specific earlier position (the indirect object)
3. **Unambiguous answer**: There's always exactly one correct name
4. **Simple enough to train small models**: We can use tiny models (64-dim, 2 layers) and still succeed

## The Hypotheses

### H1: Mamba uses localized implicit attention (Ali et al. prediction)

If true, we should see:
- ✅ Sharp peak in implicit attention matrix at IO position
- ✅ Similar attention pattern to Transformer Name Mover Head
- ✅ Ablating B vector at IO position breaks performance

**Implication**: Mamba's "state" is an illusion. It's really doing something like attention.

### H2: Mamba uses diffuse state computation (Alternative)

If true, we should see:
- ✅ Diffuse implicit attention across many positions
- ✅ Different pattern from Transformer
- ✅ Ablating single position doesn't break performance

**Implication**: Mamba genuinely uses its state in a distributed way, fundamentally different from attention.

## Experimental Design

### Phase 1: Dataset Creation

**File**: `data_ioi.py`

We create a simplified IOI dataset:
- 100 unique names (to keep vocabulary small)
- Two templates: ABB and BAB
- 10,000 training examples
- 2,000 test examples

**Key Design Choice**: Simplified from Wang et al. to make it tractable for small models.

### Phase 2: Model Training

**File**: `train_ioi.py`

We train both models with identical capacity:
- d_model = 64 (small enough to force interpretable circuits)
- 2 layers (hypothesis: L0 = duplicate detection, L1 = name moving)
- Stop when logit difference > 3.0 (confident predictions)

**Key Metric**: Logit Difference, not just accuracy. We want to see confident, crisp decisions.

### Phase 3: Attention Analysis

**File**: `analyze_ioi.py`

#### For Transformers:
1. Extract attention weights from all heads
2. Identify which head attends most to IO position from final position
3. Visualize attention pattern
4. This is the "Name Mover Head"

#### For Mamba:
1. Compute implicit attention using Ali et al. formula:
   ```
   Attn[T, j] = C_T * (∏_{k=j+1}^{T} A_k) * B_j
   ```
2. This captures which earlier positions "matter" for position T
3. Check if there's a peak at the IO position
4. Compare to Transformer pattern

### Phase 4: Ablation

**File**: `analyze_ioi.py` (ablation functions)

#### Transformer:
- Zero out attention to IO position in Name Mover Head
- Measure performance drop
- If severe drop → that circuit is critical

#### Mamba:
- Zero out B vector at IO position
- Measure performance drop
- If severe drop → localized computation (supports H1)
- If mild drop → distributed computation (supports H2)

## Interpreting Results

### Scenario A: Mamba shows sharp IO attention

**What it looks like**:
- Implicit attention heatmap has bright spot at IO position
- Pattern similar to Transformer Name Mover Head
- Ablation causes large performance drop

**Interpretation**:
- Mamba is "doing attention" through its state matrices
- The state is not truly distributed
- Supports Ali et al. "illusion of state" hypothesis

### Scenario B: Mamba shows diffuse attention

**What it looks like**:
- Implicit attention spread across many positions
- Pattern different from Transformer
- Ablation causes mild performance drop

**Interpretation**:
- Mamba uses state in a genuinely different way
- Information is distributed across the state
- State-space models are not just "efficient transformers"

### Scenario C: Mixed results

**What it looks like**:
- Some layers show sharp attention, others diffuse
- Or: sharp attention but to different positions than Transformer

**Interpretation**:
- Hybrid mechanism
- Mamba may use state differently in different layers
- More complex story than pure H1 or H2

## Expected Challenges

### Challenge 1: Implicit Attention Computation

Computing the product ∏ A_k is expensive and numerically unstable for long sequences.

**Solution**: Our sequences are only 13 tokens, so this is tractable.

### Challenge 2: Mamba Ablation

Unlike Transformers where we can hook attention, Mamba's SSM scan is deeply integrated.

**Our Approach**: Simplified ablation by zeroing B. Full ablation would require rewriting the scan.

### Challenge 3: Small Models

Our 64-dim models are tiny compared to real LLMs.

**Trade-off**: We sacrifice realism for interpretability. Small models force crisp, analyzable circuits.

## Success Criteria

This experiment is successful if we can definitively answer:

**"Does Mamba's implicit attention on IOI show a localized peak at the IO position, or is it diffuse?"**

Any answer is interesting:
- **Localized** → Major support for Ali et al., implications for SSM interpretability
- **Diffuse** → SSMs are genuinely different, need new interpretability tools
- **Mixed** → Nuanced story, opens new research questions

## Next Steps (Beyond This Experiment)

If this works, we can:

1. **Scale up**: Larger models, full IOI templates
2. **Other tasks**: Greater-than, induction heads, etc.
3. **Cross-model**: Compare Mamba, Mamba-2, RWKV, etc.
4. **Mechanistic engineering**: Can we design Mamba circuits by hand?

## References

- Wang et al. (2022): Original IOI paper showing the Transformer circuit
- Ali et al. (2024): "Illusion of State" paper proposing implicit attention
- Gu & Dao (2023): Original Mamba paper

## Quick Start

```bash
# Install
make install

# Run everything
make all

# Or step by step:
make test      # Verify code works
make train     # Train models (may take 30-60 min on CPU)
make analyze   # Run interpretability analysis
```

Results will be in `results/` directory and `ioi_results.md`.
