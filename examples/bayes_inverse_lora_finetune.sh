# This config runs LoRA fine-tuning
uv run -m examples.bayes_inverse_lora \
--dataset_path combined_dataset.csv \
--max_seq_len 224 \
--batch_size 8 \
--num_iterations 300 \
--learning_rate 3e-4 \
--lora_rank 16 \
--lora_alpha 32 \
--eval_every 20
