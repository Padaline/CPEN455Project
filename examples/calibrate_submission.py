import pandas as pd
import numpy as np
import argparse

def calibrate_submission(input_csv_path, output_csv_path='kaggle_submission_calibrated.csv', target_spam_ratio=0.5):
    """
    Calibrates the predictions to match a target class ratio.
    """
    df = pd.read_csv(input_csv_path)
    
    # Sort by prob_spam descending
    df_sorted = df.sort_values(by='prob_spam', ascending=False)
    
    # Calculate how many spam we want
    num_samples = len(df)
    num_spam = int(num_samples * target_spam_ratio)
    
    print(f"Total samples: {num_samples}")
    print(f"Target spam count: {num_spam}")
    
    # The top num_spam are predicted as 1, the rest as 0
    # We can create a mapping or just assign based on index if we preserve it
    
    # Create a Series for predictions initialized to 0
    predictions = pd.Series(0, index=df.index)
    
    # Set the indices of the top rows to 1
    top_indices = df_sorted.index[:num_spam]
    predictions[top_indices] = 1
    
    submission_df = pd.DataFrame()
    submission_df['ID'] = df['data_index'].astype(int)
    submission_df['SPAM/HAM'] = predictions
    
    print(f"\nNew prediction distribution:")
    print(submission_df['SPAM/HAM'].value_counts())
    
    submission_df.to_csv(output_csv_path, index=False)
    print(f"Saved calibrated submission to {output_csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="bayes_inverse_probs/test_dataset_probs.csv")
    parser.add_argument("--output", type=str, default="kaggle_submission_calibrated.csv")
    parser.add_argument("--ratio", type=float, default=0.5)
    args = parser.parse_args()
    
    calibrate_submission(args.input, args.output, args.ratio)
