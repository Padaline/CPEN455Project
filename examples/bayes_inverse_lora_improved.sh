#!/bin/bash

# Improved LoRA configuration for better accuracy
# Based on the naive prompting approach with LoRA fine-tuning

echo "Starting IMPROVED LoRA fine-tuning for better Kaggle performance..."
echo "Configuration:"
echo "  - Rank: 16 (higher capacity)"
echo "  - Alpha: 32"
echo "  - Learning rate: 5e-5 (lower for stability)"
echo "  - Iterations: 500 (more training)"
echo "  - Batch size: 4"
echo "  - Max seq len: 512 (capture more context)"
echo "  - Target layers: All attention + MLP"
echo "  - With improved prompt"
echo ""

WANDB_MODE=offline uv run -m examples.bayes_inverse_lora \
  --rank 16 \
  --alpha 32 \
  --lora_targets "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj" \
  --lora_dropout 0.1 \
  --batch_size 4 \
  --max_seq_len 512 \
  --num_iterations 500 \
  --learning_rate 5e-5 \
  --weight_decay 0.01 \
  --warmup_steps 50 \
  --eval_every 25 \
  --user_prompt "You are an email classifier for a corporate dataset. Output exactly one lowercase token: spam or ham. Ham: direct, personal/operational notes (replies, questions, scheduling, task-specific), short and focused, addressed to a specific person/team. Spam if either: A) Automated/system notice: repetitive subject/body; log/error text (e.g., 'general sql error', 'parsing file', 'start date : … ; hourahead hour : … ;'). B) Impersonal memo: very long, broad distribution/forward chain; corporate/legal/financial content; contains a long boilerplate legal disclaimer/footer. Rule: If any spam cue matches → spam; else → ham. Return only the label with no explanation." \
  --save_checkpoint "examples/ckpts/lora_adapter.ckpt"

echo ""
echo "Improved LoRA training complete!"
echo "Expected accuracy: 75-85%"
echo ""
echo "Next steps:"
echo "1. Run autograder: bash autograder/auto_grader.sh"
echo "2. Prepare Kaggle submission: uv run -m examples.prep_submission_kaggle"
