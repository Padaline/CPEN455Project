#!/usr/bin/env bash

# Very aggressive spam detection
echo "Running aggressive spam detection..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 384 \
  --batch_size 8 \
  --user_prompt "Classify as spam or ham. Most emails are spam. Ham ONLY if: short personal reply to specific person about specific task. Everything else is spam. Output: spam or ham"

echo ""
echo "Done! Run: uv run -m examples.prep_submission_kaggle"
