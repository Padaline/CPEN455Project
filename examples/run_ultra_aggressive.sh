#!/usr/bin/env bash

# Ultra-aggressive: assume almost everything is spam
echo "Running ultra-aggressive (95%+ spam)..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 256 \
  --batch_size 8 \
  --user_prompt "Ham only if direct personal reply. Everything else spam. Output: spam or ham"

echo "Done! Run: uv run -m examples.prep_submission_kaggle"
