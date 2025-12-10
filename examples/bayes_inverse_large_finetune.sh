# Full fine-tuning with larger dataset and more iterations
uv run -m examples.bayes_inverse \
--method full_finetune \
--dataset_path combined_dataset.csv \
--max_seq_len 224 \
--batch_size 8 \
--num_iterations 400 \
--learning_rate 1e-5
