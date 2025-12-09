#!/usr/bin/env python3

"""
Bayes inverse classification with LoRA fine-tuning.

Filepath: ./examples/bayes_inverse_lora.py
Project: CPEN455-Project-2025W1
Description: Implements LoRA-based efficient fine-tuning for spam detection.

Usage:
    uv run -m examples.bayes_inverse_lora --rank 8 --alpha 16 --num_iterations 200
"""

import os
import wandb
from dotenv import load_dotenv
from tqdm import tqdm
import argparse

import torch
from torch.utils.data import DataLoader, Subset

from autograder.dataset import CPEN455_2025_W1_Dataset
from model import LlamaModel
from model.lora import apply_lora_to_linear, count_parameters, get_lora_state_dict
from utils.weight_utils import load_model_weights
from model.config import Config
from model.tokenizer import Tokenizer
from utils.download import _resolve_snapshot_path
from utils.device import set_device
from examples.bayes_inverse import train_or_test, save_probs
from utils.logger import avg_logger, avg_acc_logger


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(0)
    
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for spam detection")
    
    # LoRA-specific arguments
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank (typical: 4-64)")
    parser.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha scaling (typical: rank or 2*rank)")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="Dropout rate for LoRA layers")
    parser.add_argument("--lora_targets", type=str, default="q_proj,v_proj", 
                       help="Comma-separated list of layers to apply LoRA (e.g., 'q_proj,v_proj' or 'q_proj,k_proj,v_proj,o_proj')")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--num_iterations", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=20)
    
    # Data arguments
    parser.add_argument("--dataset_path", type=str, default="autograder/cpen455_released_datasets/train_val_subset.csv")
    parser.add_argument("--test_dataset_path", type=str, default="autograder/cpen455_released_datasets/test_subset.csv")
    parser.add_argument("--prob_output_folder", type=str, default="bayes_inverse_probs")
    parser.add_argument("--user_prompt", type=str, default="")
    
    # Checkpoint arguments
    parser.add_argument("--save_checkpoint", type=str, default="examples/ckpts/lora_adapter.ckpt",
                       help="Path to save LoRA checkpoint")
    parser.add_argument("--eval_every", type=int, default=10, help="Evaluate every N iterations")
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    checkpoint = os.getenv("MODEL_CHECKPOINT")
    model_cache_dir = os.getenv("MODEL_CACHE_DIR")
    
    # Initialize wandb
    run = wandb.init(
        project=os.getenv("PROJECT_NAME"),
        name=f"bayes-inverse-lora_r{args.rank}_a{args.alpha}_msl{args.max_seq_len}_ni{args.num_iterations}_bs{args.batch_size}",
    )
    wandb.config.update(args)
    
    # Set device
    device = set_device()
    
    # Load tokenizer and config
    print("Loading tokenizer and config...")
    tokenizer = Tokenizer.from_pretrained(checkpoint, cache_dir=model_cache_dir)
    base_path = _resolve_snapshot_path(checkpoint, cache_dir=model_cache_dir)
    config = Config._find_config_files(base_path)
    
    # Load base model (keep on CPU initially)
    print("Loading base model...")
    model = LlamaModel(config)
    load_model_weights(model, checkpoint, cache_dir=model_cache_dir, device='cpu')
    
    # Apply LoRA to specified layers (on CPU)
    print(f"\nApplying LoRA with rank={args.rank}, alpha={args.alpha}")
    lora_targets = tuple(args.lora_targets.split(","))
    print(f"Target layers: {lora_targets}")
    
    model = apply_lora_to_linear(
        model,
        target_names=lora_targets,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.lora_dropout
    )
    
    # Freeze ALL base model parameters except LoRA
    print("\nFreezing all non-LoRA parameters...")
    for name, param in model.named_parameters():
        if 'lora_' not in name:
            param.requires_grad = False
    
    # Print parameter statistics
    stats = count_parameters(model)
    print(f"\nParameter Statistics:")
    print(f"  Total parameters: {stats['total']:,}")
    print(f"  Trainable parameters: {stats['trainable']:,}")
    print(f"  Frozen parameters: {stats['frozen']:,}")
    print(f"  LoRA parameters: {stats['lora_only']:,}")
    print(f"  Trainable percentage: {stats['trainable_percentage']:.2f}%")
    print(f"  Parameter reduction: {stats['reduction_percentage']:.2f}%")
    
    wandb.log({
        "total_parameters": stats['total'],
        "trainable_parameters": stats['trainable'],
        "lora_parameters": stats['lora_only'],
        "parameter_reduction": stats['reduction_percentage'],
    })
    
    # Now move everything to device (CPU or CUDA)
    print(f"\nMoving model to {device}...")
    model = model.to(device)
    
    # Set up datasets
    print("\nLoading datasets...")
    train_n_val_dataset = CPEN455_2025_W1_Dataset(csv_path=args.dataset_path)
    
    # Use FULL dataset, not a tiny subset!
    # Split 80% for training, 20% for validation
    total_samples = len(train_n_val_dataset)
    train_size = int(0.8 * total_samples)
    
    # Simple split without prepare_subset's aggressive subsampling
    training_dataset = Subset(train_n_val_dataset, range(0, train_size))
    val_dataset = Subset(train_n_val_dataset, range(train_size, total_samples))
    
    test_dataset = CPEN455_2025_W1_Dataset(csv_path=args.test_dataset_path)
    
    print(f"Training samples: {len(training_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Set up optimizer - only optimize LoRA parameters
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # Learning rate scheduler with warmup
    def lr_lambda(current_step):
        if current_step < args.warmup_steps:
            return float(current_step) / float(max(1, args.warmup_steps))
        return max(0.0, float(args.num_iterations - current_step) / float(max(1, args.num_iterations - args.warmup_steps)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Create checkpoint directory
    os.makedirs(os.path.dirname(args.save_checkpoint), exist_ok=True)
    os.makedirs(args.prob_output_folder, exist_ok=True)
    
    # Training loop
    print("\n" + "=" * 50)
    print("Starting LoRA fine-tuning...")
    print("=" * 50)
    
    best_val_acc = 0.0
    train_iter = iter(training_dataloader)
    
    for iteration in tqdm(range(args.num_iterations), desc="Training"):
        # Get next batch (cycle through dataset if needed)
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(training_dataloader)
            batch = next(train_iter)
        
        # Training step
        bpd, is_correct, _ = train_or_test(
            args=args,
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            optimizer=optimizer,
            is_training=True,
            device=device
        )
        
        # Log training metrics
        current_lr = scheduler.get_last_lr()[0]
        wandb.log({
            "train/bpd": bpd.item(),
            "train/accuracy": is_correct.float().mean().item(),
            "train/learning_rate": current_lr,
            "iteration": iteration,
        })
        
        # Step scheduler
        scheduler.step()
        
        # Evaluation
        if (iteration + 1) % args.eval_every == 0 or iteration == args.num_iterations - 1:
            print(f"\n[Iteration {iteration + 1}] Evaluating...")
            
            val_acc_logger = avg_acc_logger()
            val_bpd_logger = avg_logger()
            
            model.eval()
            with torch.no_grad():
                for val_batch in tqdm(val_dataloader, desc="Validation", leave=False):
                    bpd, is_correct, _ = train_or_test(
                        args=args,
                        model=model,
                        tokenizer=tokenizer,
                        batch=val_batch,
                        is_training=False,
                        device=device
                    )
                    val_acc_logger.update(is_correct)
                    val_bpd_logger.update(bpd.item())
            
            val_acc = val_acc_logger.compute_accuracy()
            val_bpd = val_bpd_logger.compute_average()
            
            print(f"Validation - Accuracy: {val_acc:.4f}, BPD: {val_bpd:.4f}")
            
            wandb.log({
                "val/accuracy": val_acc,
                "val/bpd": val_bpd,
                "iteration": iteration,
            })
            
            # Save best checkpoint
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"New best validation accuracy: {best_val_acc:.4f}")
                print(f"Saving LoRA checkpoint to {args.save_checkpoint}")
                
                lora_state = get_lora_state_dict(model)
                torch.save({
                    'lora_state_dict': lora_state,
                    'config': {
                        'rank': args.rank,
                        'alpha': args.alpha,
                        'lora_dropout': args.lora_dropout,
                        'lora_targets': args.lora_targets,
                    },
                    'iteration': iteration,
                    'val_accuracy': val_acc,
                    'val_bpd': val_bpd,
                }, args.save_checkpoint)
                
                wandb.log({
                    "best_val_accuracy": best_val_acc,
                    "iteration": iteration,
                })
    
    # Final evaluation and save probabilities
    print("\n" + "=" * 50)
    print("Training completed! Generating final predictions...")
    print("=" * 50)
    
    # Load best checkpoint
    print(f"\nLoading best checkpoint from {args.save_checkpoint}")
    checkpoint_data = torch.load(args.save_checkpoint)
    model.load_state_dict(checkpoint_data['lora_state_dict'], strict=False)
    
    # Save probabilities
    train_n_val_dataloader = DataLoader(train_n_val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print("\nGenerating predictions on train+val set...")
    save_probs(args, model, tokenizer, train_n_val_dataloader, device=device, name="train_n_val")
    
    print("Generating predictions on test set...")
    save_probs(args, model, tokenizer, test_dataloader, device=device, name="test")
    
    print(f"\nProbabilities saved to {args.prob_output_folder}/")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print("\nDone! You can now run:")
    print("  bash autograder/auto_grader.sh")
    print("  uv run -m examples.prep_submission_kaggle")
    
    wandb.finish()
