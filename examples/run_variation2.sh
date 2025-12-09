#!/usr/bin/env bash

# Variation: Focus on what spam IS rather than what ham IS
echo "Running variation 2 (spam-focused)..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 256 \
  --batch_size 8 \
  --user_prompt "Email classification. Spam: system logs, error messages, automated reports, mass corporate memos, forwarded chains, legal disclaimers. Ham: personal work messages. Output: spam or ham"

echo "Done! Run: uv run -m examples.prep_submission_kaggle"
