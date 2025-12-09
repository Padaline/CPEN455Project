#!/usr/bin/env bash

# Combined approach: LoRA fine-tuned model + optimized prompt
echo "Running LoRA + Prompt combination..."
echo ""
echo "Strategy: Use LoRA-trained model with aggressive spam detection prompt"
echo "LoRA checkpoint: examples/ckpts/lora_adapter.ckpt"
echo ""

WANDB_MODE=offline uv run -m examples.save_prob_example \
  --batch_size 8 \
  --max_seq_len 384 \
  --lora_checkpoint "examples/ckpts/lora_adapter.ckpt" \
  --user_prompt "Classify as spam or ham. Most emails are spam. Ham ONLY if: short personal reply to specific person about specific task. Everything else is spam. Output: spam or ham"

echo ""
echo "Done! Now run: uv run -m examples.prep_submission_kaggle"
