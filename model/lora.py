#!/usr/bin/env python3

"""
LoRA (Low-Rank Adaptation) implementation for efficient fine-tuning.

Filepath: ./model/lora.py
Project: CPEN455-Project-2025W1
Description: LoRA layers that adapt pre-trained models with low-rank decomposition.

Reference: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)
https://arxiv.org/abs/2106.09685

LoRA introduces trainable low-rank decomposition matrices to adapt pre-trained weights
without modifying them. For a weight matrix W, LoRA adds: ΔW = BA where B ∈ R^(d×r) 
and A ∈ R^(r×k) with rank r << min(d,k).

Key advantages:
- Drastically reduces trainable parameters
- No inference latency overhead (can merge weights)
- Multiple task-specific adapters can be swapped
- Original weights remain frozen

Usage:
    from model.lora import LoRALinear, apply_lora_to_model
"""

import torch
from torch import nn
import math
from typing import Optional


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.
    
    Implements: h = W₀x + (BA)x where:
    - W₀: Frozen pre-trained weights [out_features, in_features]
    - B: Trainable down-projection [out_features, rank]
    - A: Trainable up-projection [rank, in_features]
    - rank r << min(out_features, in_features)
    
    The key insight is that task-specific weight updates often have low intrinsic rank,
    so we can parameterize them efficiently as BA instead of directly learning ΔW.
    
    During training:
    - Only A and B are updated (frozen W₀)
    - Reduces parameters from d×k to r(d+k)
    
    During inference (optional merge):
    - Compute W = W₀ + αBA once
    - No additional overhead
    
    Args:
        base_layer: Pre-trained linear layer to adapt
        rank: Rank of the low-rank decomposition (typical: 4-64)
        alpha: Scaling factor for LoRA weights (typical: rank or 2×rank)
        dropout: Dropout probability for LoRA path
        
    Example:
        >>> base_linear = nn.Linear(768, 768)
        >>> lora_linear = LoRALinear(base_linear, rank=8, alpha=16)
        >>> # Only ~12K trainable params instead of ~589K
        >>> x = torch.randn(2, 10, 768)
        >>> output = lora_linear(x)  # shape: [2, 10, 768]
    """
    
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        """
        Initialize LoRA linear layer.
        
        Args:
            base_layer: Frozen pre-trained linear layer
            rank: Rank r of low-rank decomposition
            alpha: Scaling factor (LoRA contribution scaled by alpha/rank)
            dropout: Dropout rate on LoRA path
        """
        super().__init__()
        
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # Freeze base layer
        for param in self.base_layer.parameters():
            param.requires_grad = False
        
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        
        # LoRA matrices: A is initialized with Kaiming uniform, B with zeros
        # This ensures that initially ΔW = BA = 0, so we start from the pre-trained model
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # Initialize A with Kaiming uniform (same as nn.Linear default)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B is initialized to zero, so initially LoRA contributes nothing
        nn.init.zeros_(self.lora_B)
        
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        
        # Flag to merge weights for inference
        self.merged = False
    
    def merge_weights(self):
        """
        Merge LoRA weights into base layer for inference efficiency.
        
        Computes: W = W₀ + α/r × BA
        
        After merging, forward pass is a single matrix multiplication with no overhead.
        Call this before deployment or when you want maximum inference speed.
        """
        if not self.merged:
            # Compute ΔW = BA scaled by alpha/rank
            delta_w = self.lora_B @ self.lora_A * self.scaling
            # Add to base weights
            self.base_layer.weight.data += delta_w
            self.merged = True
    
    def unmerge_weights(self):
        """
        Unmerge LoRA weights from base layer.
        
        Useful if you want to switch between different LoRA adapters or continue training.
        """
        if self.merged:
            delta_w = self.lora_B @ self.lora_A * self.scaling
            self.base_layer.weight.data -= delta_w
            self.merged = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with LoRA adaptation.
        
        Computes: y = W₀x + dropout(BA)x × (α/r)
        
        Args:
            x: Input tensor [..., in_features]
            
        Returns:
            Output tensor [..., out_features]
        """
        # Base layer forward pass (frozen weights)
        base_output = self.base_layer(x)
        
        if self.merged:
            # If merged, LoRA is already in base weights
            return base_output
        
        # LoRA adaptation: x @ A^T @ B^T scaled
        # More efficient than computing BA first
        lora_output = self.dropout(x) @ self.lora_A.T @ self.lora_B.T * self.scaling
        
        return base_output + lora_output
    
    def extra_repr(self) -> str:
        """String representation showing LoRA parameters."""
        return f"in_features={self.base_layer.in_features}, out_features={self.base_layer.out_features}, rank={self.rank}, alpha={self.alpha}, merged={self.merged}"


def apply_lora_to_linear(
    module: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> nn.Module:
    """
    Recursively replace specified linear layers with LoRA versions.
    
    This function traverses the module tree and replaces linear layers whose names
    match the target patterns with LoRA-adapted versions.
    
    Common target patterns:
    - Attention: ("q_proj", "k_proj", "v_proj", "o_proj")
    - Attention + MLP: ("q_proj", "v_proj", "gate_proj", "up_proj", "down_proj")
    - All linear: None (will match all nn.Linear layers)
    
    Args:
        module: PyTorch module to modify
        target_names: Tuple of layer names to adapt (None = all linear layers)
        rank: LoRA rank
        alpha: LoRA alpha scaling
        dropout: Dropout rate
        
    Returns:
        Modified module with LoRA layers
        
    Example:
        >>> from model import LlamaModel
        >>> model = LlamaModel(config)
        >>> # Apply LoRA only to attention projections
        >>> model = apply_lora_to_linear(model, target_names=("q_proj", "v_proj"))
        >>> # Count trainable parameters
        >>> trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            # Check if this layer should be adapted
            if target_names is None or name in target_names:
                # Replace with LoRA version
                lora_layer = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
                setattr(module, name, lora_layer)
        else:
            # Recursively apply to child modules
            apply_lora_to_linear(child, target_names, rank, alpha, dropout)
    
    return module


def count_parameters(model: nn.Module, only_trainable: bool = True) -> dict:
    """
    Count parameters in a model.
    
    Args:
        model: PyTorch model
        only_trainable: If True, count only trainable parameters
        
    Returns:
        Dictionary with parameter counts and breakdown
        
    Example:
        >>> model = apply_lora_to_linear(base_model, rank=8)
        >>> stats = count_parameters(model)
        >>> print(f"Trainable: {stats['trainable']:,}")
        >>> print(f"Reduction: {stats['reduction_percentage']:.2f}%")
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    # Count LoRA parameters
    lora_params = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            lora_params += module.lora_A.numel() + module.lora_B.numel()
    
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "lora_only": lora_params,
        "trainable_percentage": 100 * trainable / total if total > 0 else 0,
        "reduction_percentage": 100 * (1 - trainable / total) if total > 0 else 0,
    }


def get_lora_state_dict(model: nn.Module) -> dict:
    """
    Extract only LoRA parameters from a model.
    
    This creates a lightweight checkpoint containing only the LoRA adapters,
    which can be loaded on top of the base model.
    
    Args:
        model: Model with LoRA layers
        
    Returns:
        State dict containing only LoRA parameters
        
    Example:
        >>> lora_state = get_lora_state_dict(model)
        >>> torch.save(lora_state, "lora_adapter.ckpt")
        >>> # Later: model = apply_lora_to_linear(base_model)
        >>> # model.load_state_dict(lora_state, strict=False)
    """
    lora_state = {}
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            lora_state[name] = param.data.clone()
    return lora_state


def load_lora_weights(model: nn.Module, lora_state_dict: dict) -> None:
    """
    Load LoRA weights into a model.
    
    Args:
        model: Model with LoRA layers
        lora_state_dict: State dict containing LoRA parameters
        
    Example:
        >>> model = apply_lora_to_linear(base_model, rank=8)
        >>> lora_weights = torch.load("lora_adapter.ckpt")
        >>> load_lora_weights(model, lora_weights)
    """
    # Use strict=False to load only LoRA parameters
    missing, unexpected = model.load_state_dict(lora_state_dict, strict=False)
    
    # Filter out expected missing keys (base model weights)
    lora_missing = [k for k in missing if "lora_" in k]
    
    if lora_missing:
        print(f"Warning: Missing LoRA keys: {lora_missing}")
    if unexpected:
        print(f"Warning: Unexpected keys: {unexpected}")
    
    print(f"Loaded {len(lora_state_dict)} LoRA parameters")


if __name__ == "__main__":
    # Example usage
    print("=" * 50)
    print("LoRA Implementation Test")
    print("=" * 50)
    
    # Create a simple model
    base_linear = nn.Linear(768, 768)
    print(f"\nBase linear parameters: {sum(p.numel() for p in base_linear.parameters()):,}")
    
    # Apply LoRA
    lora_linear = LoRALinear(base_linear, rank=8, alpha=16)
    stats = count_parameters(lora_linear)
    
    print(f"\nLoRA linear parameters:")
    print(f"  Total: {stats['total']:,}")
    print(f"  Trainable: {stats['trainable']:,}")
    print(f"  Frozen: {stats['frozen']:,}")
    print(f"  Reduction: {stats['reduction_percentage']:.2f}%")
    
    # Test forward pass
    x = torch.randn(2, 10, 768)
    output = lora_linear(x)
    print(f"\nForward pass successful: {output.shape}")
    
    # Test merging
    lora_linear.merge_weights()
    print(f"Merged: {lora_linear.merged}")
    output_merged = lora_linear(x)
    print(f"Output shape after merge: {output_merged.shape}")
