# Conservative fine-tuning to avoid overfitting
# 420 samples, batch size 16 => ~26 steps per epoch
# 100 iterations => ~4 epochs
uv run -m examples.bayes_inverse \
--method full_finetune \
--dataset_path combined_dataset.csv \
--max_seq_len 224 \
--batch_size 16 \
--num_iterations 100 \
--learning_rate 1e-5
