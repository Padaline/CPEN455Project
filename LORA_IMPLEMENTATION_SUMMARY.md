# LoRA Implementation Summary

## What I've Implemented

I've created a complete LoRA (Low-Rank Adaptation) implementation for your CPEN455 spam detection project. Here's what you now have:

## Files Created/Modified

### 1. Core LoRA Implementation
- **`model/lora.py`** - Complete LoRA implementation with:
  - `LoRALinear` class: Efficient low-rank adaptation layer
  - `apply_lora_to_linear()`: Automatically applies LoRA to specified layers
  - `count_parameters()`: Utility to see parameter reduction
  - `get_lora_state_dict()`: Save only LoRA weights (small checkpoint)
  - `load_lora_weights()`: Load LoRA adapters

### 2. Training Script
- **`examples/bayes_inverse_lora.py`** - Full training pipeline:
  - Automatic LoRA application to base model
  - Efficient training (only LoRA params updated)
  - Validation every N iterations
  - Automatic checkpoint saving (best model)
  - WandB logging for monitoring
  - Learning rate warmup and scheduling

### 3. Convenience Scripts
- **`examples/bayes_inverse_lora.sh`** - Quick start (recommended settings)
- **`examples/bayes_inverse_lora_high_perf.sh`** - High performance configuration

### 4. Updated Files
- **`examples/save_prob_example.py`** - Now automatically loads LoRA checkpoints
- **`model/__init__.py`** - Exports LoRA components

### 5. Documentation
- **`LORA_README.md`** - Comprehensive guide on using LoRA

## How to Use

### Quick Start (3 steps):

```bash
# 1. Train LoRA model (~10-15 minutes)
bash examples/bayes_inverse_lora.sh

# 2. Run autograder to check accuracy
bash autograder/auto_grader.sh

# 3. Prepare Kaggle submission
uv run -m examples.prep_submission_kaggle
```

### What Happens During Training

1. **Load base model** (135M parameters)
2. **Apply LoRA** (adds ~100K-500K trainable parameters)
3. **Freeze base model** (original weights not modified)
4. **Train only LoRA adapters** (99% parameter reduction!)
5. **Save best checkpoint** based on validation accuracy
6. **Generate predictions** on train+val and test sets

### Expected Results

With the default configuration:
- **Training time**: 10-15 minutes (CPU), 2-3 minutes (GPU)
- **Trainable parameters**: ~0.2% of original model
- **Expected accuracy**: 80-85% (potentially higher with tuning)
- **Checkpoint size**: 1-5 MB (vs. 500+ MB for full model)

## Key Advantages of LoRA

1. **Efficiency**: Train only ~0.2% of parameters
2. **Speed**: Much faster than full fine-tuning
3. **Memory**: Lower memory requirements
4. **Quality**: Often matches or beats full fine-tuning
5. **Modularity**: Can train multiple adapters for different tasks

## Customization Options

### Rank (capacity)
```bash
--rank 4   # Minimal (fastest, ~50K params)
--rank 8   # Recommended (good balance)
--rank 16  # High capacity (~200K params)
--rank 32  # Maximum (slower but best results)
```

### Target Layers (what to adapt)
```bash
--lora_targets "q_proj,v_proj"              # Fast, efficient
--lora_targets "q_proj,k_proj,v_proj,o_proj"  # Recommended
--lora_targets "q_proj,v_proj,gate_proj,up_proj,down_proj"  # Maximum
```

### Training Duration
```bash
--num_iterations 100   # Quick experiment
--num_iterations 200   # Default
--num_iterations 400   # High performance
```

## Checkpoint System

### Automatic Saving
The training script automatically saves the **best checkpoint** based on validation accuracy to:
```
examples/ckpts/lora_adapter.ckpt
```

### Checkpoint Contents
```python
{
    'lora_state_dict': {...},      # LoRA weights (A and B matrices)
    'config': {                     # LoRA configuration
        'rank': 8,
        'alpha': 16.0,
        'lora_dropout': 0.05,
        'lora_targets': 'q_proj,v_proj',
    },
    'iteration': 199,
    'val_accuracy': 0.8542,        # Best validation accuracy
    'val_bpd': 2.1234,
}
```

### Automatic Loading
When you run `save_prob_example.py`, it automatically:
1. Checks for `examples/ckpts/lora_adapter.ckpt`
2. Loads LoRA config from checkpoint
3. Applies LoRA to base model
4. Loads trained weights
5. Generates predictions

## For Your Submission

### What to Submit

1. **Checkpoint** (required if using LoRA):
   ```
   examples/ckpts/lora_adapter.ckpt
   ```

2. **Code**:
   - `model/lora.py`
   - `examples/bayes_inverse_lora.py`
   - Modified `examples/save_prob_example.py`

3. **Report** - Include:
   - Explanation of LoRA approach
   - Parameter reduction statistics
   - Training curves (from WandB)
   - Comparison with baseline methods
   - Ablation studies (different ranks, targets)

### README Note
The README says:
> Keep only necessary checkpoint in `examples/ckpts/` (If you don't use model ensemble methods or LoRA, only keep one checkpoint)

You're using LoRA, so **keep one checkpoint**:
- `examples/ckpts/lora_adapter.ckpt` ← Your best LoRA model

### Grading Interface
The autograder will:
1. Run `examples/save_prob_example.py`
2. It will automatically detect and load your LoRA checkpoint
3. Generate predictions
4. Evaluate accuracy

**Important**: Make sure `examples/ckpts/lora_adapter.ckpt` exists before running the autograder!

## Troubleshooting

### "No LoRA checkpoint found"
- You haven't trained yet → Run `bash examples/bayes_inverse_lora.sh`
- Checkpoint is elsewhere → Use `--lora_checkpoint path/to/checkpoint.ckpt`

### Out of Memory
Reduce batch size and/or sequence length:
```bash
uv run -m examples.bayes_inverse_lora --batch_size 2 --max_seq_len 256
```

### Low Accuracy
- Train longer: `--num_iterations 400`
- Increase rank: `--rank 16`
- Add more layers: `--lora_targets "q_proj,k_proj,v_proj,o_proj"`
- Better prompt: `--user_prompt "Your classification prompt here"`

## Advanced Usage

### Training with Custom Prompt
```bash
uv run -m examples.bayes_inverse_lora \
  --user_prompt "Classify this email as spam or ham. Consider: sender, content, formatting." \
  --num_iterations 300
```

### Multiple Runs (Hyperparameter Search)
```bash
# Try different ranks
for rank in 4 8 16; do
  uv run -m examples.bayes_inverse_lora \
    --rank $rank \
    --save_checkpoint "examples/ckpts/lora_r${rank}.ckpt"
done
```

### Load Specific Checkpoint
```bash
uv run -m examples.save_prob_example \
  --lora_checkpoint "examples/ckpts/lora_r16.ckpt"
```

## Next Steps

1. **Train your first model**:
   ```bash
   bash examples/bayes_inverse_lora.sh
   ```

2. **Check results**:
   ```bash
   bash autograder/auto_grader.sh
   ```

3. **If accuracy is good (>80%)**:
   - Prepare Kaggle submission
   - Write report section on LoRA

4. **If accuracy needs improvement**:
   - Try high-performance config: `bash examples/bayes_inverse_lora_high_perf.sh`
   - Experiment with different ranks
   - Add a better user prompt
   - Train longer (more iterations)

## Monitoring Training

Watch training progress in real-time:
- **Terminal**: Shows iteration, validation accuracy, BPD
- **WandB**: Visit the logged URL for detailed metrics and plots

Example terminal output:
```
Training: 100%|██████████| 200/200 [10:23<00:00,  3.12s/it]

[Iteration 200] Evaluating...
Validation - Accuracy: 0.8542, BPD: 2.1234
New best validation accuracy: 0.8542
Saving LoRA checkpoint to examples/ckpts/lora_adapter.ckpt
```

## Questions?

Refer to:
- `LORA_README.md` - Detailed usage guide
- `model/lora.py` - Implementation with detailed docstrings
- [LoRA Paper](https://arxiv.org/abs/2106.09685) - Original research

Good luck with your project! 🚀
