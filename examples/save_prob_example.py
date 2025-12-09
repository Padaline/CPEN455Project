#!/usr/bin/env python3

"""
Minimal save probabilities example for SmolLM2-135M-Instruct.

Filepath: ./examples/save_prob_example.py
Project: CPEN455-Project-2025W1
Description: This script demonstrates how to save the predicted probabilities of a model on a test dataset.

Usage:
    uv run -m examples.save_prob_example
"""

import os
from dotenv import load_dotenv
import argparse

import torch
from torch.utils.data import DataLoader

from autograder.dataset import CPEN455_2025_W1_Dataset
from model import LlamaModel
from model.lora import apply_lora_to_linear, load_lora_weights
from utils.weight_utils import load_model_weights
from model.config import Config
from model.tokenizer import Tokenizer
from utils.download import _resolve_snapshot_path
from utils.device import set_device
from examples.bayes_inverse import save_probs

if __name__ == "__main__":
    # random seed for reproducibility
    torch.manual_seed(0)
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--test_dataset_path", type=str, default="autograder/cpen455_released_datasets/test_subset.csv")
    parser.add_argument("--prob_output_folder", type=str, default="bayes_inverse_probs")
    parser.add_argument("--user_prompt", type=str, default="")
    
    # Training hyperparameters
    parser.add_argument("--num_iterations", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    
    # LoRA checkpoint loading
    parser.add_argument("--lora_checkpoint", type=str, default="examples/ckpts/lora_adapter.ckpt",
                       help="Path to LoRA checkpoint file (leave as is if not using LoRA)")
    
    args = parser.parse_args()

    load_dotenv()
    
    checkpoint = os.getenv("MODEL_CHECKPOINT")
    model_cache_dir = os.getenv("MODEL_CACHE_DIR")
    
    # Set device to GPU if available, to MPS if on Mac with M-series chip, else CPU
    device = set_device()

    # Load tokenizer and config
    tokenizer = Tokenizer.from_pretrained(checkpoint, cache_dir=model_cache_dir)
    
    base_path = _resolve_snapshot_path(checkpoint, cache_dir=model_cache_dir)
    config = Config._find_config_files(base_path)

    # Load model
    model = LlamaModel(config)
    load_model_weights(model, checkpoint, cache_dir=model_cache_dir, device=device)
    
    # Load LoRA checkpoint if it exists
    if os.path.exists(args.lora_checkpoint):
        print(f"\nLoading LoRA checkpoint from {args.lora_checkpoint}")
        checkpoint_data = torch.load(args.lora_checkpoint, map_location='cpu')
        
        # Extract LoRA config
        lora_config = checkpoint_data.get('config', {})
        rank = lora_config.get('rank', 8)
        alpha = lora_config.get('alpha', 16.0)
        lora_dropout = lora_config.get('lora_dropout', 0.0)
        lora_targets = lora_config.get('lora_targets', 'q_proj,v_proj')
        
        print(f"LoRA config: rank={rank}, alpha={alpha}, targets={lora_targets}")
        
        # Apply LoRA to model
        lora_targets_tuple = tuple(lora_targets.split(','))
        model = apply_lora_to_linear(
            model,
            target_names=lora_targets_tuple,
            rank=rank,
            alpha=alpha,
            dropout=lora_dropout
        )
        
        # Load LoRA weights
        lora_state = checkpoint_data['lora_state_dict']
        load_lora_weights(model, lora_state)
        
        # Freeze all non-LoRA parameters
        for name, param in model.named_parameters():
            if 'lora_' not in name:
                param.requires_grad = False
        
        print(f"Loaded LoRA checkpoint (val_accuracy: {checkpoint_data.get('val_accuracy', 'N/A')})")
    else:
        print(f"\nNo LoRA checkpoint found at {args.lora_checkpoint}")
        print("Using base model without LoRA")
    
    model = model.to(device)
    model.eval()
    
    test_dataset = CPEN455_2025_W1_Dataset(csv_path=args.test_dataset_path)
    
    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False
        )
    
    save_probs(args, model, tokenizer, test_dataloader, device=device, name = "test")
