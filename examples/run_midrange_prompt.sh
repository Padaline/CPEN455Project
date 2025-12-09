#!/usr/bin/env bash

# Mid-range spam detection - balance between simple and conservative
echo "Running mid-range spam detection..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 384 \
  --batch_size 8 \
  --user_prompt "Classify email as spam or ham. Spam: automated system messages, error logs, mass corporate announcements. Ham: personal work emails between colleagues. Output: spam or ham"

echo ""
echo "Done! Run: uv run -m examples.prep_submission_kaggle"
