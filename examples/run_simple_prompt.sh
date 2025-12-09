#!/usr/bin/env bash

# Simpler, more direct prompt for SmolLM
echo "Running simplified naive prompting..."

WANDB_MODE=offline uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 256 \
  --batch_size 8 \
  --user_prompt "Classify as spam or ham. Spam = automated logs, mass emails, long corporate memos. Ham = direct work messages, replies, specific people. Output one word: spam or ham."

echo ""
echo "Done! Run: uv run -m examples.prep_submission_kaggle"
