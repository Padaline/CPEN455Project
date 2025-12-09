#!/usr/bin/env bash

# LoRA with balanced prompt
echo "Running LoRA + Balanced Prompt..."

WANDB_MODE=offline uv run -m examples.save_prob_example \
  --batch_size 8 \
  --max_seq_len 384 \
  --lora_checkpoint "examples/ckpts/lora_adapter.ckpt" \
  --user_prompt "Classify email as spam or ham. Spam: automated system messages, error logs, mass corporate announcements. Ham: personal work emails between colleagues. Output: spam or ham"

echo ""
echo "Done! Run: uv run -m examples.prep_submission_kaggle"
