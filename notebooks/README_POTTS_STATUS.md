# Potts Model DCA Implementation Status

## Current Issue

The implementation in `potts_dca_training.ipynb` encounters a low-level API issue with THRML's categorical variable sampling. The error occurs when trying to create proper state structures for `CategoricalNode` blocks.

## What Works

1. ✅ Data loading and encoding (8871 sequences, 53 positions, 21 states)
2. ✅ MSA statistics computation (single-site and pairwise frequencies)
3. ✅ Parameter initialization (fields and couplings)
4. ✅ Factor creation (`CategoricalEBMFactor` for fields and couplings)
5. ✅ Model structure (`FactorizedEBM`)

## What Doesn't Work

The block Gibbs sampling fails with state shape mismatches. The issue is:
- THRML expects specific state shapes for categorical variables
- The library lacks clear documentation/examples for multi-state categorical models
- Examples only show SpinNode (binary) models with `IsingEBM` and `IsingSamplingProgram`

## Error Summary

```
TypeError: Cannot concatenate arrays with different numbers of dimensions
RuntimeError: Categorical states must be scalar (actually means must be 2D)
```

## Alternative Approaches

### Option 1: Use a Different Library
- **pydca**: Python implementation of DCA with mean-field and pseudolikelihood
- **PyTorch DCA**: Direct implementation in PyTorch
- Pros: Mature, documented, proven for protein MSA
- Cons: Not using THRML hardware optimization

### Option 2: Fix THRML Implementation
Need to:
1. Find or create proper state initialization for categorical models
2. Understand the expected state shape structure
3. Possibly implement a custom sampling program similar to `IsingSamplingProgram`

### Option 3: Simplified Approach
Use THRML for just the Gibbs sampling core, implement training loop manually with simpler data structures.

## Next Steps

1. **Contact Extropic/check THRML issues** for categorical model examples
2. **Try alternative DCA libraries** (pydca, arDCA) for comparison
3. **Implement basic pseudolikelihood DCA** without MCMC sampling as baseline
4. **Wait for THRML documentation updates** on categorical models

## Files

- `potts_dca_training.ipynb`: Main notebook (partially working)
- `data/PF00014_mgap6_nodup.fasta`: MSA data
- This file: Status documentation

## Code Structure Reference

The attempted implementation follows standard DCA:

```python
# Model: Potts with pairwise interactions
Energy(s) = -Σᵢ hᵢ(sᵢ) - Σᵢ<ⱼ Jᵢⱼ(sᵢ, sⱼ)

# Training: Persistent Contrastive Divergence
∇L = ⟨stats⟩_data - ⟨stats⟩_model

# Update: Gradient descent with L2 regularization
θ ← θ + η(∇L - λθ)
```

The mathematical approach is sound; the issue is purely with THRML's low-level categorical sampling API.
