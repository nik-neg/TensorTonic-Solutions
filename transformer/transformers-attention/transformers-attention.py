import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product attention.
    """
    # Your code here
    d_k = K.shape[-1]
    
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    
    attn = torch.softmax(scores, dim=-1)
        
    return torch.matmul(attn, V)