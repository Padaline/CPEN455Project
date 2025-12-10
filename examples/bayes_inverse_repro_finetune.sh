# Reproduce the 82% run
uv run -m examples.bayes_inverse \
--method full_finetune \
--dataset_path combined_dataset_repro.csv \
--max_seq_len 224 \
--batch_size 8 \
--num_iterations 200 \
--learning_rate 1e-5
