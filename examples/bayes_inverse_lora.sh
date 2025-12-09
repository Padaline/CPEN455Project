#!/bin/bash

# LoRA training with recommended hyperparameters
# This configuration balances training time and performance

echo "Starting LoRA fine-tuning for spam detection..."
echo "Configuration:"
echo "  - Rank: 8"
echo "  - Alpha: 16"
echo "  - Learning rate: 1e-4"
echo "  - Iterations: 200"
echo "  - Batch size: 8"
echo ""

WANDB_MODE=offline uv run -m examples.bayes_inverse_lora \
  --rank 8 \
  --alpha 16 \
  --lora_targets "q_proj,v_proj" \
  --lora_dropout 0.05 \
  --batch_size 8 \
  --max_seq_len 256 \
  --num_iterations 200 \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --warmup_steps 20 \
  --eval_every 10 \
  --save_checkpoint "examples/ckpts/lora_adapter.ckpt"

echo ""
echo "Training complete! Checkpoint saved to examples/ckpts/lora_adapter.ckpt"
echo ""
echo "Next steps:"
echo "1. Run autograder: bash autograder/auto_grader.sh"
echo "2. Prepare Kaggle submission: uv run -m examples.prep_submission_kaggle"
