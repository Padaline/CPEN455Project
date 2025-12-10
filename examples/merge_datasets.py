import pandas as pd
import os

def merge_datasets():
    original_path = 'autograder/cpen455_released_datasets/train_val_subset.csv'
    synthetic_path = 'synthetic_dataset_large.csv'
    output_path = 'combined_dataset.csv'

    if not os.path.exists(original_path):
        print(f"Error: Original dataset not found at {original_path}")
        return

    if not os.path.exists(synthetic_path):
        print(f"Error: Synthetic dataset not found at {synthetic_path}")
        return

    print("Loading datasets...")
    original_df = pd.read_csv(original_path)
    synthetic_df = pd.read_csv(synthetic_path)

    print(f"Original dataset size: {len(original_df)}")
    print(f"Synthetic dataset size: {len(synthetic_df)}")

    # Ensure columns match
    # Original: Index,Subject,Message,Spam/Ham
    # Synthetic: Index,Subject,Message,Spam/Ham
    
    # We need to update the Index of synthetic data to continue from original
    max_index = original_df['Index'].max()
    synthetic_df['Index'] = range(max_index + 1, max_index + 1 + len(synthetic_df))

    combined_df = pd.concat([original_df, synthetic_df], ignore_index=True)
    
    print(f"Combined dataset size: {len(combined_df)}")
    
    combined_df.to_csv(output_path, index=False)
    print(f"Saved combined dataset to {output_path}")

if __name__ == "__main__":
    merge_datasets()
