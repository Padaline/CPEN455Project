#!/usr/bin/env bash

# Conservative spam detection - reduce false positives
echo "Running conservative spam detection..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 384 \
  --batch_size 8 \
  --user_prompt "Classify as spam or ham. Ham = normal work emails (replies, meetings, questions, updates with names). Spam ONLY if: system error logs OR mass HR/admin OR long legal/banking disclaimers. When unsure, say ham. Output one word: spam or ham"

echo ""
echo "Done! Run: uv run -m examples.prep_submission_kaggle"
