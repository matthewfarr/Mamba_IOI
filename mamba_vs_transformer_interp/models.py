"""
Pure PyTorch implementations of Mamba and GPT for IOI task.
Small models to force crisp, interpretable circuits.

Architecture:
- Vocab size: ~110 (100 names + 10 special tokens)
- d_model: 64
- Layers: 2 (Layer 0: detect repetition, Layer 1: move the name)
- Mamba State Size (N): 16
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# ============================================================================
# Mamba Implementation
# ============================================================================

class MambaBlock(nn.Module):
    """
    Single Mamba block with selective SSM.
    Based on Gu & Dao (2023).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state  # N in the paper
        self.d_conv = d_conv
        self.d_inner = d_model * expand

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Convolution (for local context)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        # SSM parameters (selective)
        self.x_proj = nn.Linear(self.d_inner, d_state + d_state + self.d_inner, bias=False)

        # SSM initialization (following S4D-Lin)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float().repeat(self.d_inner, 1)))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            x: (batch, seqlen, d_model)

        Returns:
            output: (batch, seqlen, d_model)
            cache: dict with SSM states for analysis
        """
        batch, seqlen, d_model = x.shape

        # Input projection: split into x and gate
        xz = self.in_proj(x)  # (batch, seqlen, d_inner * 2)
        x_proj, z = xz.chunk(2, dim=-1)  # Each (batch, seqlen, d_inner)

        # Convolution (with causal masking)
        x_conv = self.conv1d(x_proj.transpose(1, 2))[:, :, :seqlen].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # SSM parameters (selective based on input)
        x_dbl = self.x_proj(x_conv)  # (batch, seqlen, d_state*2 + d_inner)
        delta, B, C = torch.split(
            x_dbl,
            [self.d_inner, self.d_state, self.d_state],
            dim=-1
        )

        delta = F.softplus(delta)  # (batch, seqlen, d_inner)

        # Discretization: continuous -> discrete
        A = -torch.exp(self.A_log)  # (d_inner, d_state)
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (batch, seqlen, d_inner, d_state)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # (batch, seqlen, d_inner, d_state)

        # SSM scan (sequential)
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device)
        hs = []

        for t in range(seqlen):
            h = deltaA[:, t] * h + deltaB[:, t] * x_conv[:, t].unsqueeze(-1)
            hs.append(h)

        h_stack = torch.stack(hs, dim=1)  # (batch, seqlen, d_inner, d_state)

        # Output
        y = (h_stack @ C.unsqueeze(-1)).squeeze(-1)  # (batch, seqlen, d_inner)
        y = y + self.D * x_conv  # Skip connection

        # Gate
        y = y * F.silu(z)

        # Output projection
        output = self.out_proj(y)

        # Cache for analysis
        cache = {
            'deltaA': deltaA,  # (batch, seqlen, d_inner, d_state)
            'deltaB': deltaB,  # (batch, seqlen, d_inner, d_state)
            'C': C,            # (batch, seqlen, d_state)
            'h': h_stack,      # (batch, seqlen, d_inner, d_state)
        }

        return output, cache


class MambaLM(nn.Module):
    """
    Language model with Mamba blocks.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Args:
            input_ids: (batch, seqlen)
            return_cache: Whether to return SSM states

        Returns:
            logits: (batch, seqlen, vocab_size)
            caches: List of cache dicts (if return_cache=True)
        """
        x = self.embedding(input_ids)

        caches = []
        for layer in self.layers:
            x, cache = layer(x)
            if return_cache:
                caches.append(cache)

        x = self.norm(x)
        logits = self.lm_head(x)

        return logits, (caches if return_cache else None)


# ============================================================================
# Transformer Implementation
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Standard multi-head attention with causal masking.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (batch, seqlen, d_model)
            return_attn: Whether to return attention weights

        Returns:
            output: (batch, seqlen, d_model)
            attn_weights: (batch, n_heads, seqlen, seqlen) if return_attn
        """
        batch, seqlen, d_model = x.shape

        # QKV projection
        qkv = self.qkv_proj(x)  # (batch, seqlen, 3*d_model)
        qkv = qkv.reshape(batch, seqlen, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, n_heads, seqlen, d_head)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Causal mask
        mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))

        # Attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention
        out = torch.matmul(attn_weights, v)  # (batch, n_heads, seqlen, d_head)
        out = out.transpose(1, 2).reshape(batch, seqlen, d_model)

        # Output projection
        output = self.out_proj(out)

        return output, (attn_weights if return_attn else None)


class TransformerBlock(nn.Module):
    """
    Standard Transformer block with attention and FFN.
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (batch, seqlen, d_model)
            return_attn: Whether to return attention weights

        Returns:
            output: (batch, seqlen, d_model)
            attn_weights: (batch, n_heads, seqlen, seqlen) if return_attn
        """
        # Attention
        attn_out, attn_weights = self.attn(self.ln1(x), return_attn=return_attn)
        x = x + attn_out

        # FFN
        x = x + self.ffn(self.ln2(x))

        return x, attn_weights


class TransformerLM(nn.Module):
    """
    GPT-style Transformer language model.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(1024, d_model)  # Max sequence length
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Args:
            input_ids: (batch, seqlen)
            return_attn: Whether to return attention weights

        Returns:
            logits: (batch, seqlen, vocab_size)
            attn_weights: List of (batch, n_heads, seqlen, seqlen) per layer
        """
        batch, seqlen = input_ids.shape

        # Embeddings
        positions = torch.arange(seqlen, device=input_ids.device).unsqueeze(0)
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        x = self.dropout(x)

        # Transformer layers
        attn_weights_list = []
        for layer in self.layers:
            x, attn_weights = layer(x, return_attn=return_attn)
            if return_attn:
                attn_weights_list.append(attn_weights)

        # Final norm and head
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits, (attn_weights_list if return_attn else None)


if __name__ == '__main__':
    # Test the models
    print("Testing Mamba and Transformer models for IOI task...")

    vocab_size = 110
    d_model = 64
    n_layers = 2
    batch_size = 4
    seqlen = 13  # Length of IOI sequences

    # Create dummy input
    input_ids = torch.randint(0, vocab_size, (batch_size, seqlen))

    # Test Mamba
    print("\n" + "="*50)
    print("Testing MambaLM...")
    mamba = MambaLM(vocab_size, d_model, n_layers, d_state=16)
    logits, caches = mamba(input_ids, return_cache=True)
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Number of cached layers: {len(caches)}")
    print(f"Parameters: {sum(p.numel() for p in mamba.parameters()):,}")

    # Test Transformer
    print("\n" + "="*50)
    print("Testing TransformerLM...")
    transformer = TransformerLM(vocab_size, d_model, n_layers, n_heads=4)
    logits, attn_weights = transformer(input_ids, return_attn=True)
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Attention weights per layer: {len(attn_weights)}")
    print(f"Attention weight shape: {attn_weights[0].shape}")
    print(f"Parameters: {sum(p.numel() for p in transformer.parameters()):,}")
