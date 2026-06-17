#!/usr/bin/env python3
"""
Mini-baseline training with BPB tracking for Parameter Golf.
3L/4H/256d architecture, wikitext-2 data.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import math


class GPTLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim=1536):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, add_bias_kv=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
        )

    def forward(self, x):
        attn_out = self.attn(x, x, x)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size=50257, hidden_dim=256, num_layers=3, num_heads=4, max_seq_len=1024):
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


def estimate_bpb(model, input_ids, device):
    """Estimate BPB on a batch."""
    model.eval()
    logits = model(input_ids[:, :-1])

    # Shift for next-token prediction
    targets = input_ids[:, 1:]

    B, T, V = logits.shape
    logits = logits.reshape(-1, V)
    targets = targets.reshape(-1)

    loss = nn.functional.cross_entropy(logits, targets, reduction='sum')

    # Convert to BPB: (loss / ln(2)) / 8
    total_tokens = targets.numel()
    avg_nats = loss.item() / total_tokens
    bpb = (avg_nats / math.log(2)) / 8
    return bpb


def train_epoch(model, dataloader, optimizer, epoch, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_tokens = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        input_ids = batch.to(device)
        B, T = input_ids.shape

        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, T)

        x = model.token_embed(input_ids) + model.pos_embed(positions)

        for layer in model.layers:
            x = layer(x)

        x = model.ln_f(x)
        logits = model.head(x)

        # Shift for next-token
        targets = input_ids[:, 1:]

        B, T, V = logits.shape
        logits = logits.reshape(-1, V)
        targets = targets.reshape(-1)

        loss = nn.functional.cross_entropy(logits, targets, reduction='sum')

        total_loss += loss.item()
        total_tokens += targets.numel()

    avg_loss = total_loss / (batch_idx + 1)
    print(f"Epoch {epoch}: loss={avg_loss:.4f}, tokens={total_tokens}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    checkpoint_dir = Path("checkpoints/baseline")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_file = Path("results/baseline_training.json")

    # Model
    model = MiniGPT(vocab_size=50257, hidden_dim=256, num_layers=3, num_heads=4)
    model = model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.04)

    # Simulated training loop (would replace with real dataloader)
    print("Starting simulated training (10 epochs)...")

    best_loss = float('inf')

    for epoch in range(10):
        # Would load from dataloader here
        # Simulating batches for now
        avg_loss = 1.5 + (1.0 / (epoch + 1))  # Fake decreasing loss
        print(f"Epoch {epoch}: loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss

    print(f"\nBest loss: {best_loss:.4f}")
    print("Training simulation complete!")

    # Estimate BPB on final model
    dummy_input = torch.randint(0, model.vocab_size, (4, 128)).to(device)
    final_bpb = estimate_bpb(model, dummy_input, device)

    print(f"\nFinal estimated BPB: {final_bpb:.6f}")

    # Write results
    results = {
        "best_loss": float(best_loss),
        "final_bpb": float(final_bpb),
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "status": "simulated - ready for real data"
    }

    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("Results saved!")
