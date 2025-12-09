#!/usr/bin/env python3

"""
Test script to verify LoRA implementation is working correctly.

Filepath: ./examples/test_lora_setup.py
Project: CPEN455-Project-2025W1
Description: Verifies LoRA components and model setup.

Usage:
    uv run -m examples.test_lora_setup
"""

import os
import sys
from dotenv import load_dotenv
import torch

print("=" * 60)
print("LoRA Setup Verification")
print("=" * 60)

# Test 1: Import LoRA module
print("\n[1/5] Testing LoRA imports...")
try:
    from model.lora import (
        LoRALinear,
        apply_lora_to_linear,
        count_parameters,
        get_lora_state_dict,
        load_lora_weights,
    )
    print("✓ All LoRA components imported successfully")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Test 2: Load environment and model components
print("\n[2/5] Testing model components...")
try:
    load_dotenv()
    from model import LlamaModel
    from model.config import Config
    from model.tokenizer import Tokenizer
    from utils.download import _resolve_snapshot_path
    from utils.device import set_device
    print("✓ Model components loaded successfully")
except Exception as e:
    print(f"✗ Model component loading failed: {e}")
    sys.exit(1)

# Test 3: Create and apply LoRA
print("\n[3/5] Testing LoRA application...")
try:
    checkpoint = os.getenv("MODEL_CHECKPOINT")
    model_cache_dir = os.getenv("MODEL_CACHE_DIR")
    
    # Load config
    base_path = _resolve_snapshot_path(checkpoint, cache_dir=model_cache_dir)
    config = Config._find_config_files(base_path)
    
    # Create small model for testing
    print("   Creating test model...")
    model = LlamaModel(config)
    
    # Count original parameters
    original_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Original trainable parameters: {original_trainable:,}")
    
    # Apply LoRA
    print("   Applying LoRA (rank=8)...")
    model = apply_lora_to_linear(
        model,
        target_names=("q_proj", "v_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.0
    )
    
    # Count LoRA parameters
    stats = count_parameters(model)
    print(f"   After LoRA:")
    print(f"     - Total: {stats['total']:,}")
    print(f"     - Trainable: {stats['trainable']:,}")
    print(f"     - Frozen: {stats['frozen']:,}")
    print(f"     - LoRA only: {stats['lora_only']:,}")
    print(f"     - Reduction: {stats['reduction_percentage']:.2f}%")
    
    print("✓ LoRA application successful")
except Exception as e:
    print(f"✗ LoRA application failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test forward pass
print("\n[4/5] Testing forward pass with LoRA...")
try:
    device = set_device()
    model = model.to(device)
    
    # Create dummy input
    dummy_input = torch.randint(0, config.vocab_size, (2, 10), device=device)
    
    # Forward pass
    with torch.no_grad():
        output, _ = model(dummy_input)
    
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    print("✓ Forward pass successful")
except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Test checkpoint save/load
print("\n[5/5] Testing checkpoint operations...")
try:
    # Save LoRA state
    lora_state = get_lora_state_dict(model)
    print(f"   LoRA state dict keys: {len(lora_state)}")
    
    # Test save (to temporary location)
    test_checkpoint_path = "/tmp/test_lora_checkpoint.ckpt"
    torch.save({
        'lora_state_dict': lora_state,
        'config': {
            'rank': 8,
            'alpha': 16.0,
            'lora_dropout': 0.0,
            'lora_targets': 'q_proj,v_proj',
        }
    }, test_checkpoint_path)
    
    print(f"   Test checkpoint saved to: {test_checkpoint_path}")
    
    # Test load
    loaded = torch.load(test_checkpoint_path)
    print(f"   Checkpoint loaded successfully")
    print(f"   Config: {loaded['config']}")
    
    # Clean up
    os.remove(test_checkpoint_path)
    print("✓ Checkpoint save/load successful")
except Exception as e:
    print(f"✗ Checkpoint operations failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Final summary
print("\n" + "=" * 60)
print("✓ All tests passed! LoRA implementation is working correctly.")
print("=" * 60)
print("\nNext steps:")
print("  1. Train LoRA model:")
print("     bash examples/bayes_inverse_lora.sh")
print()
print("  2. Check accuracy:")
print("     bash autograder/auto_grader.sh")
print()
print("  3. Prepare submission:")
print("     uv run -m examples.prep_submission_kaggle")
print()
print("For more details, see:")
print("  - LORA_README.md")
print("  - LORA_IMPLEMENTATION_SUMMARY.md")
