import torch
import torch.nn as nn
import math
from typing import Dict, Type

class LoRALayer(nn.Module):
    def __init__(self, linear_layer: nn.Linear, rank: int = 4, alpha: int = 16):
        super().__init__()
        self.linear = linear_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # LoRA weights
        # A is (in_features, rank), B is (rank, out_features)
        # We want x @ A @ B. x is (..., in_features).
        # (..., in) @ (in, r) -> (..., r)
        # (..., r) @ (r, out) -> (..., out)
        self.lora_a = nn.Parameter(torch.zeros(linear_layer.in_features, rank))
        self.lora_b = nn.Parameter(torch.zeros(rank, linear_layer.out_features))
        
        # Initialize
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)
        
        # Freeze original weights
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_a @ self.lora_b) * self.scaling

def apply_lora(model: nn.Module, rank: int = 4, alpha: int = 16, target_modules: list = ["q_proj", "v_proj"]):
    """
    Applies LoRA to specific linear layers in the model.
    """
    # Freeze the entire model first
    for param in model.parameters():
        param.requires_grad = False
        
    for name, module in model.named_modules():
        if any(t in name for t in target_modules) and isinstance(module, nn.Linear):
            # Find the parent module to replace the layer
            parent_name = name.rsplit('.', 1)[0]
            child_name = name.rsplit('.', 1)[1]
            
            # Get parent module
            if parent_name == name: # Top level
                parent = model
            else:
                parent = model.get_submodule(parent_name)
            
            # Create LoRA layer
            lora_layer = LoRALayer(module, rank=rank, alpha=alpha)
            
            # Replace
            setattr(parent, child_name, lora_layer)
            
    return model

def get_lora_params(model: nn.Module):
    """
    Returns a list of LoRA parameters for the optimizer.
    """
    params = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALayer):
            params.append(module.lora_a)
            params.append(module.lora_b)
    return params
