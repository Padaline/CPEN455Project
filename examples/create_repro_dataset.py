import pandas as pd
import os

def create_repro_dataset():
    original_path = 'autograder/cpen455_released_datasets/train_val_subset.csv'
    synthetic_path = 'synthetic_dataset_large.csv'
    output_path = 'combined_dataset_repro.csv'

    if not os.path.exists(original_path):
        print(f"Error: Original dataset not found at {original_path}")
        return

    if not os.path.exists(synthetic_path):
        print(f"Error: Synthetic dataset not found at {synthetic_path}")
        return

    print("Loading datasets...")
    original_df = pd.read_csv(original_path)
    synthetic_df = pd.read_csv(synthetic_path)

    # Select 50 spam and 50 ham from synthetic
    spam_df = synthetic_df[synthetic_df['Spam/Ham'] == 1].head(50)
    ham_df = synthetic_df[synthetic_df['Spam/Ham'] == 0].head(50)
    
    synthetic_subset = pd.concat([spam_df, ham_df])

    print(f"Original dataset size: {len(original_df)}")
    print(f"Synthetic subset size: {len(synthetic_subset)}")

    # Update Index
    max_index = original_df['Index'].max()
    synthetic_subset['Index'] = range(max_index + 1, max_index + 1 + len(synthetic_subset))

    combined_df = pd.concat([original_df, synthetic_subset], ignore_index=True)
    
    print(f"Combined dataset size: {len(combined_df)}")
    
    combined_df.to_csv(output_path, index=False)
    print(f"Saved reproduction dataset to {output_path}")

if __name__ == "__main__":
    create_repro_dataset()
