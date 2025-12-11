# This config uses the synthetic dataset
uv run -m examples.bayes_inverse \
--method full_finetune \
--max_seq_len 224 \
--batch_size 8 \
--num_iterations 200 \
--dataset_path combined_dataset.csv
--learning_rate 3e-6
