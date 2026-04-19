#!/usr/bin/env python3
"""
Mini baseline for Parameter Golf.
Target: <1.2244 BPB (smaller model, <16MB)
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import math


class GPTLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim=1536):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        # Compatible with PyTorch 2.11+
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, add_bias_kv=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
        )

    def forward(self, x):
        # MultiheadAttention returns tuple (output, attention_weights)
        attn_out, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size=50257, hidden_dim=384, num_layers=6, num_heads=8, max_seq_len=1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_dim)

        self.layers = nn.ModuleList([
            GPTLayer(hidden_dim, num_heads, ff_dim=hidden_dim * 4)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

        # Tie weights
        self.head.weight = self.token_embed.weight

    def forward(self, input_ids):
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)

        x = self.token_embed(input_ids) + self.pos_embed(positions)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Ultra-mini model to fit 16MB
    model = MiniGPT(vocab_size=50257, hidden_dim=256, num_layers=3, num_heads=4)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Int6 size estimate
    estimated_size_bits = total_params * 6
    estimated_size_mb = estimated_size_bits / (8 * 1024 * 1024)

    print(f"Estimated model size (int6 + zstd-22): {estimated_size_mb:.2f} MB")

    if estimated_size_mb <= 16.0:
        print(f"✓ Model within 16MB limit ({estimated_size_mb:.2f} MB)")
    else:
        print(f"✗ Model exceeds 16MB limit ({estimated_size_mb:.2f} MB)")
        print(f"  Need to reduce by {(estimated_size_mb - 16.0) / estimated_size_mb * 100:.1f}%")

    # Validation run
    dummy_input = torch.randint(0, model.vocab_size, (2, 128)).to(device)
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")

    print("Mini baseline compiled successfully!")


if __name__ == "__main__":
    main()
