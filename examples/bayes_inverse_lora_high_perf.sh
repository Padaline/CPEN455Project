#!/bin/bash

# High-performance LoRA configuration
# Uses higher rank and more training iterations for better accuracy

echo "Starting HIGH-PERFORMANCE LoRA fine-tuning..."
echo "Configuration:"
echo "  - Rank: 16 (higher capacity)"
echo "  - Alpha: 32"
echo "  - Learning rate: 1e-4"
echo "  - Iterations: 400"
echo "  - Batch size: 4"
echo "  - Target layers: q_proj, k_proj, v_proj, o_proj (all attention)"
echo ""

WANDB_MODE=offline uv run -m examples.bayes_inverse_lora \
  --rank 16 \
  --alpha 32 \
  --lora_targets "q_proj,k_proj,v_proj,o_proj" \
  --lora_dropout 0.05 \
  --batch_size 4 \
  --max_seq_len 512 \
  --num_iterations 400 \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --warmup_steps 40 \
  --eval_every 20 \
  --save_checkpoint "examples/ckpts/lora_adapter.ckpt"

echo ""
echo "High-performance training complete!"
echo "Checkpoint saved to examples/ckpts/lora_adapter.ckpt"
