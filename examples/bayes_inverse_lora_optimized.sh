#!/bin/bash

# Optimized LoRA for spam detection using FULL dataset
# Strategy: Use the strong naive prompting approach + light LoRA fine-tuning

echo "Starting OPTIMIZED LoRA training with full dataset..."
echo "Configuration:"
echo "  - Using ALL 415 training samples (not subset)"
echo "  - Rank: 8 (focused adaptation)"
echo "  - Alpha: 16"
echo "  - Learning rate: 1e-4"
echo "  - Iterations: 800"
echo "  - Batch size: 8"
echo "  - Max seq len: 384 (balanced)"
echo "  - Target: q_proj, v_proj (attention only)"
echo "  - Using proven naive prompting strategy"
echo ""

WANDB_MODE=offline uv run -m examples.bayes_inverse_lora \
  --rank 8 \
  --alpha 16 \
  --lora_targets "q_proj,v_proj" \
  --lora_dropout 0.05 \
  --batch_size 8 \
  --max_seq_len 384 \
  --num_iterations 800 \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --warmup_steps 80 \
  --eval_every 50 \
  --user_prompt "You are an email classifier for a corporate dataset. Output exactly one lowercase token: spam or ham. Ham: direct, personal/operational notes (replies, questions, scheduling, task-specific), short and focused, addressed to a specific person/team. Spam if either: A) Automated/system notice: repetitive subject/body; log/error text (e.g., 'general sql error', 'parsing file', 'start date : … ; hourahead hour : … ;'). B) Impersonal memo: very long, broad distribution/forward chain; corporate/legal/financial content; contains a long boilerplate legal disclaimer/footer. Rule: If any spam cue matches → spam; else → ham. Return only the label with no explanation." \
  --save_checkpoint "examples/ckpts/lora_adapter.ckpt"

echo ""
echo "Training complete! Expected accuracy: 80-88%"
echo ""
echo "Next steps:"
echo "1. Prepare submission: uv run -m examples.prep_submission_kaggle"
echo "2. Upload kaggle_submission.csv to Kaggle"
