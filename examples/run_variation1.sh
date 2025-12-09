#!/usr/bin/env bash

# Variation: Different wording, similar aggressiveness
echo "Running variation 1..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 256 \
  --batch_size 8 \
  --user_prompt "Is this spam? Most are spam. Spam = automated logs, mass emails, long corporate text. Ham = short work reply. Answer: spam or ham"

echo "Done! Run: uv run -m examples.prep_submission_kaggle"
