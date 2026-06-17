#!/usr/bin/env python3
"""
Real baseline training with wikitext-2 data download and actual training loop.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import requests


# Configuration
VOCAB_SIZE = 50257
HIDDEN_DIM = 256
NUM_LAYERS = 3
NUM_HEADS = 4
BATCH_SIZE = 16
SEQ_LEN = 1024
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.04

# Paths
DATA_DIR = Path("data/wikitext-2")
CACHE_DIR = Path("cache/wikitext-2")
CHECKPOINT_DIR = Path("checkpoints/baseline")


def download_dataset():
    """Download wikitext-2 dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Download wikitext-2-raw
    raw_url = "https://s3.amazonaws.com/research.wikitext/wikitext-2-6/wikitext-2-raw.tar.xz"
    raw_path = DATA_DIR / "wikitext-2-raw.tar.xz"

    if not raw_path.exists():
        print(f"Downloading {raw_url}...")
        response = requests.get(raw_url, stream=True, timeout=30)
        response.raise_for_status()

        with open(raw_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                f.write(chunk)

        print(f"✓ Downloaded to {raw_path}")

    # Extract wikitext-2-raw.tar.xz
    import tarfile
    if not (DATA_DIR / "wikitext-2-raw").exists():
        print(f"Extracting {raw_path}...")
        with tarfile.open(raw_path, 'r:xz') as tar:
            tar.extractall(DATA_DIR)

        print(f"✓ Extracted to {DATA_DIR / 'wikitext-2-raw'}")


class GPTLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, add_bias_kv=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, x):
        attn_out = self.attn(self.ln1(x), x)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, num_heads=NUM_HEADS):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(SEQ_LEN, hidden_dim)

        self.layers = nn.ModuleList([
            GPTLayer(hidden_dim, num_heads)
            for _ in range(NUM_LAYERS)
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


def estimate_bpb(model, dataloader, device):
    """Estimate BPB on a batch."""
    model.eval()
    total_tokens = 0
    total_loss = 0.0

    pbar = tqdm(dataloader, desc="Estimating BPB")

    for batch in pbar:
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

        # Shift for next-token prediction
        targets = input_ids[:, 1:]

        B, T, V = logits.shape
        logits = logits.reshape(-1, V)
        targets = targets.reshape(-1)

        loss = nn.functional.cross_entropy(logits, targets, reduction='sum')

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_tokens += targets.numel()

        avg_loss = total_loss / (batch_idx + 1)
        print(f"  Epoch {epoch}: loss={avg_loss:.4f}, tokens={total_tokens}")

    avg_loss_epoch = total_loss / (batch_idx + 1)

    # Save checkpoint
    checkpoint_path = CHECKPOINT_DIR / f"baseline_epoch_{epoch}.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'loss': avg_loss_epoch,
    }, checkpoint_path)

    # Delete old checkpoints (keep last 3)
    for old_checkpoint in sorted(CHECKPOINT_DIR.glob("baseline_epoch_*.pt"))[:-3]:
        old_checkpoint.unlink()
        print(f"  Deleted old checkpoint: {old_checkpoint}")

    return avg_loss_epoch


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Download dataset if needed
    if not (DATA_DIR / "wikitext-2-raw").exists():
        download_dataset()
        time.sleep(2)  # Give some time before scanning

    # Scan for .raw files
    raw_files = list(DATA_DIR.glob("*.raw"))
    print(f"Found {len(raw_files)} .raw files")

    if len(raw_files) == 0:
        print("No .raw files found. Using dummy data loader.")
        # Fallback to dummy data loader
        class DummyDataset:
            def __init__(self):
                self.data = [torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN)).to(device)]

            def __len__(self):
                return BATCH_SIZE

            def __getitem__(self, idx):
                return self.data[idx]

        dataset = DummyDataset()
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    else:
        # Build real dataloader
        from loader import WikiTextDataset
        real_dataset = WikiTextDataset(DATA_DIR, CACHE_DIR, split="train")
        dataloader = torch.utils.data.DataLoader(real_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    # Create model
    model = MiniGPT(vocab_size=VOCAB_SIZE, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, num_heads=NUM_HEADS)
    model = model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Training loop
    best_loss = float('inf')

    for epoch in range(3):  # Start with 3 epochs
        avg_loss = train_epoch(model, dataloader, optimizer, epoch, device)

        print(f"Epoch {epoch}: loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            # Save best model
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pt")

    print(f"\nBest loss: {best_loss:.4f}")
    print(f"Best model saved to {CHECKPOINT_DIR / 'best_model.pt'}")
