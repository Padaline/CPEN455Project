#!/usr/bin/env bash

# Balanced prompt based on actual spam/ham patterns
echo "Running balanced naive prompting..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 384 \
  --batch_size 8 \
  --user_prompt "Classify this email as 'spam' or 'ham'.

Spam = automated system logs (errors, parsing, SQL), HR bulk transfers, forwarded chains with legal disclaimers, banking/financial formal notices.

Ham = direct replies between named people, meeting invites, work questions, project updates.

Output only: spam or ham"

echo ""
echo "Done! Run: uv run -m examples.prep_submission_kaggle"
