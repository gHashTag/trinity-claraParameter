#!/usr/bin/env python3
"""
Baseline training script for Parameter Golf.
Target: 1.2244 BPB reproduction on wikitext-2.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import math


class GPTLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim=1536):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
        )

    def forward(self, x):
        # Self-attention with residual
        attn_out, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + attn_out
        # MLP with residual
        x = x + self.mlp(self.ln2(x))
        return x


class BaselineGPT(nn.Module):
    def __init__(self, vocab_size, hidden_dim, num_layers, num_heads, max_seq_len=1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_dim)

        self.layers = nn.ModuleList([
            GPTLayer(hidden_dim, num_heads, ff_dim=hidden_dim * 3)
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


@torch.no_grad()
def estimate_bpb(model, dataloader, device):
    """Estimate Bits Per Byte (BPB) on validation set."""
    model.eval()
    total_tokens = 0
    total_loss = 0.0

    for batch in dataloader:
        input_ids = batch.to(device)
        logits = model(input_ids[:, :-1])

        # Shift for next-token prediction
        targets = input_ids[:, 1:]

        B, T, V = logits.shape
        logits = logits.reshape(-1, V)
        targets = targets.reshape(-1)

        loss = nn.functional.cross_entropy(logits, targets, reduction='sum')

        total_loss += loss.item()
        total_tokens += targets.numel()

    # Convert to BPB: (loss / ln(2)) / 8
    avg_nats = total_loss / total_tokens
    bpb = (avg_nats / math.log(2)) / 8
    return bpb


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model config
    vocab_size = 50257  # GPT-2
    hidden_dim = 512
    num_layers = 10
    num_heads = 8

    model = BaselineGPT(vocab_size, hidden_dim, num_layers, num_heads)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Simple dummy data for now (would load wikitext-2 in production)
    # For CPU testing, we'll just validate model compiles
    dummy_input = torch.randint(0, vocab_size, (2, 128)).to(device)

    with torch.no_grad():
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")

    print("Baseline model compiled successfully!")
    print("Next steps: load wikitext-2 data, train, evaluate BPB")

    # Estimate model size (16MB target)
    # Int6 quantization: 6 bits per parameter
    estimated_size_bits = total_params * 6
    estimated_size_mb = estimated_size_bits / (8 * 1024 * 1024)
    print(f"Estimated model size (int6): {estimated_size_mb:.2f} MB")

    # Check if within 16MB limit
    if estimated_size_mb <= 16.0:
        print(f"✓ Model within 16MB limit ({estimated_size_mb:.2f} MB)")
    else:
        print(f"✗ Model exceeds 16MB limit ({estimated_size_mb:.2f} MB)")
        print(f"  Need to reduce params by {(estimated_size_mb - 16) / estimated_size_mb * 100:.1f}%")


if __name__ == "__main__":
    main()
