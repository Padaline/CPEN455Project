# LoRA Implementation Guide

## Overview

This project now includes a complete LoRA (Low-Rank Adaptation) implementation for efficient fine-tuning of the spam detection model. LoRA allows you to adapt the pre-trained model with significantly fewer trainable parameters (~0.1-1% of original) while achieving comparable or better performance than full fine-tuning.

## What is LoRA?

LoRA introduces trainable low-rank matrices to adapt frozen pre-trained weights:
- **Original model**: ~135M parameters (all trainable in full fine-tuning)
- **LoRA model**: ~135M parameters (only ~100K-500K trainable!)
- **Key benefit**: Much faster training, less memory, same or better accuracy

For details, see the paper: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)

## Quick Start

### 1. Basic LoRA Training (Recommended)

Train with default settings optimized for quick experimentation:

```bash
bash examples/bayes_inverse_lora.sh
```

This uses:
- Rank: 8
- Alpha: 16
- Targets: q_proj, v_proj (query and value projections in attention)
- Iterations: 200
- Training time: ~10-15 minutes on CPU, ~2-3 minutes on GPU

### 2. High-Performance LoRA Training

For maximum accuracy (takes longer):

```bash
bash examples/bayes_inverse_lora_high_perf.sh
```

This uses:
- Rank: 16 (higher capacity)
- Alpha: 32
- Targets: q_proj, k_proj, v_proj, o_proj (all attention projections)
- Iterations: 400
- Training time: ~20-30 minutes on CPU, ~5-7 minutes on GPU

### 3. Custom Training

Customize hyperparameters:

```bash
uv run -m examples.bayes_inverse_lora \
  --rank 8 \
  --alpha 16 \
  --lora_targets "q_proj,v_proj,gate_proj,up_proj,down_proj" \
  --num_iterations 300 \
  --learning_rate 1e-4 \
  --batch_size 8
```

## Key Hyperparameters

### LoRA-Specific

| Parameter | Description | Typical Values | Impact |
|-----------|-------------|----------------|--------|
| `--rank` | Rank of low-rank matrices | 4, 8, 16, 32, 64 | Higher = more capacity but more parameters |
| `--alpha` | Scaling factor | rank, 2×rank | Controls LoRA contribution strength |
| `--lora_targets` | Which layers to adapt | See below | More layers = more parameters |
| `--lora_dropout` | Dropout on LoRA path | 0.0, 0.05, 0.1 | Helps prevent overfitting |

### Training

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `--learning_rate` | Learning rate | 1e-4 to 1e-3 |
| `--num_iterations` | Training steps | 200-400 |
| `--batch_size` | Batch size | 4-16 |
| `--max_seq_len` | Max sequence length | 256-512 |
| `--weight_decay` | L2 regularization | 0.01 |

### Target Layers

You can apply LoRA to different combinations of layers:

```bash
# Attention only (most common, efficient)
--lora_targets "q_proj,v_proj"              # Query + Value (minimal)
--lora_targets "q_proj,k_proj,v_proj"       # Query + Key + Value
--lora_targets "q_proj,k_proj,v_proj,o_proj"  # All attention (recommended)

# Attention + MLP (more parameters, potentially better)
--lora_targets "q_proj,v_proj,gate_proj,up_proj,down_proj"

# Everything (maximum adaptation)
--lora_targets "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
```

## Understanding the Output

During training, you'll see:

```
Parameter Statistics:
  Total parameters: 134,706,176
  Trainable parameters: 262,144      ← Only this much is trained!
  Frozen parameters: 134,444,032
  LoRA parameters: 262,144
  Trainable percentage: 0.19%        ← 99.81% reduction!
  Parameter reduction: 99.81%
```

Validation metrics:
```
[Iteration 100] Evaluating...
Validation - Accuracy: 0.8542, BPD: 2.1234
New best validation accuracy: 0.8542
Saving LoRA checkpoint to examples/ckpts/lora_adapter.ckpt
```

## File Structure

After training, you'll have:

```
examples/
├── ckpts/
│   └── lora_adapter.ckpt          ← LoRA weights (small, ~1-5 MB)
└── bayes_inverse_lora.py          ← Training script

model/
└── lora.py                         ← LoRA implementation

bayes_inverse_probs/
├── train_n_val_dataset_probs.csv  ← Generated predictions
└── test_dataset_probs.csv
```

## Using the Trained Model

The `save_prob_example.py` script automatically detects and loads LoRA checkpoints:

```bash
uv run -m examples.save_prob_example
```

It will:
1. Load the base model
2. Detect `examples/ckpts/lora_adapter.ckpt`
3. Apply LoRA with saved config
4. Load trained LoRA weights
5. Generate predictions

## Running the Autograder

After training, evaluate your model:

```bash
bash autograder/auto_grader.sh
```

## Submitting to Kaggle

Generate the submission file:

```bash
uv run -m examples.prep_submission_kaggle \
  --input bayes_inverse_probs/test_dataset_probs.csv \
  --output kaggle_submission.csv
```

Then upload `kaggle_submission.csv` to the [Kaggle competition](https://www.kaggle.com/t/7bd983ca8e064c9aa7f13cf1ecbdbf23).

## Troubleshooting

### "No LoRA checkpoint found"

If you see this message when running `save_prob_example.py`, it means:
- You haven't trained a LoRA model yet, OR
- The checkpoint is in a different location

Solution:
```bash
# Train first
bash examples/bayes_inverse_lora.sh

# Or specify custom checkpoint path
uv run -m examples.save_prob_example --lora_checkpoint path/to/your/checkpoint.ckpt
```

### Out of Memory

If you run out of memory during training:
1. Reduce `--batch_size` (try 4 or 2)
2. Reduce `--max_seq_len` (try 256 or 128)
3. Reduce `--rank` (try 4 instead of 8)

```bash
uv run -m examples.bayes_inverse_lora \
  --rank 4 \
  --batch_size 2 \
  --max_seq_len 256
```

### Low Accuracy

If validation accuracy is low:
1. Increase `--num_iterations` (try 400-800)
2. Increase `--rank` (try 16 or 32)
3. Add more target layers (include MLP layers)
4. Adjust learning rate (try 5e-5 or 2e-4)
5. Add a better user prompt with `--user_prompt`

## Advanced: Understanding the Checkpoint

The saved checkpoint contains:

```python
{
    'lora_state_dict': {...},          # LoRA weights (A and B matrices)
    'config': {
        'rank': 8,
        'alpha': 16.0,
        'lora_dropout': 0.05,
        'lora_targets': 'q_proj,v_proj',
    },
    'iteration': 199,
    'val_accuracy': 0.8542,
    'val_bpd': 2.1234,
}
```

You can inspect it with:

```python
import torch
ckpt = torch.load('examples/ckpts/lora_adapter.ckpt')
print(f"Validation accuracy: {ckpt['val_accuracy']}")
print(f"Config: {ckpt['config']}")
```

## Tips for Best Results

1. **Start small**: Begin with rank 8, 200 iterations
2. **Monitor validation**: Check accuracy every 10-20 iterations
3. **Experiment**: Try different target layers and ranks
4. **Use prompts**: Add a good `--user_prompt` for better performance
5. **Be patient**: LoRA is efficient but still needs sufficient training

## Comparison with Other Methods

| Method | Trainable Params | Training Time | Typical Accuracy |
|--------|-----------------|---------------|------------------|
| Zero-shot | 0 | 0 | ~50-60% |
| Naive Prompting | 0 | 0 | ~60-70% |
| LoRA (rank 8) | ~0.2% | 10-15 min | ~80-85% |
| LoRA (rank 16) | ~0.4% | 20-30 min | ~85-90% |
| Full Fine-tune | 100% | 60-120 min | ~85-90% |

## References

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [Original LLaMA Paper](https://arxiv.org/abs/2302.13971)
