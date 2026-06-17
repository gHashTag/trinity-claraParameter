#!/usr/bin/env python3
"""
Wikitext-2 data loader for Parameter Golf.
Tokenizes text and yields batches for training.
"""

import os
import json
from pathlib import Path
from typing import Iterator, Tuple
from tqdm import tqdm


# Configuration
DATA_DIR = Path("data/wikitext-2")
CACHE_DIR = Path("cache/wikitext-2")
BATCH_SIZE = 32
SEQ_LEN = 1024
MIN_CHARS = 100

# GPT-2 tokenizer (50257 vocab)
class Tokenizer:
    def __init__(self, vocab_path: str = None):
        self.vocab = {}
        self.vocab_path = vocab_path

    def load_vocab(self, vocab_path: str) -> None:
        if self.vocab_path == vocab_path:
            return  # Already loaded

        print(f"Loading vocabulary from {vocab_path}...")
        with open(vocab_path, 'r', encoding='utf-8') as f:
            for line in f:
                idx = int(line.strip())
                token = line.strip()
                self.vocab[token] = idx
        self.vocab_path = vocab_path
        print(f"Vocabulary loaded: {len(self.vocab):,} tokens")

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        tokens = []
        current_token = ""
        for char in text:
            if char == " ":
                if current_token:
                    tokens.append(self.vocab.get(current_token, self.vocab.get(" ")))
                    current_token = ""
            else:
                current_token += char
        return tokens

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back to text."""
        # Create reverse mapping
        idx_to_token = {idx: token for token, idx in self.vocab.items()}
        return ''.join([idx_to_token[idx] for idx in ids])


class WikiTextDataset:
    """Wikitext-2 dataset with caching."""
    def __init__(self, data_dir: Path, cache_dir: Path, split: str = "train"):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.split = split
        self.tokenizer = Tokenizer()

        # Load vocabulary
        vocab_path = data_dir / "vocab.txt"
        if vocab_path.exists():
            self.tokenizer.load_vocab(str(vocab_path))

    def _load_text_files(self, glob_pattern: str) -> Iterator[Tuple[str, str]]:
        """Load text files matching glob pattern."""
        cache_file = self.cache_dir / f"files_{self.split}.json"
        files_to_process = []

        # Check cache
        if cache_file.exists():
            with open(cache_file, 'r') as f:
                cached = json.load(f)
                files_to_process = cached
            print(f"Loaded {len(files_to_process)} files from cache")

        # Find matching files
        for path in self.data_dir.glob(glob_pattern):
            files_to_process.append(str(path))

        print(f"Processing {len(files_to_process)} files...")

        for file_path in tqdm(files_to_process, desc="Loading files"):
            with open(file_path, 'r', encoding='utf-8') as f:
                title = file_path.stem
                text = f.read()

                yield (title, text)

    def get_batch_iterator(self, files: list[str]) -> Iterator[Tuple[list[int], torch.Tensor]]:
        """Generate training batches."""
        import torch

        all_batches = []
        current_batch = []
        current_length = 0

        for title, text in tqdm(files, desc="Building batches"):
            tokens = self.tokenizer.encode(text)

            # Truncate or pad to SEQ_LEN
            if len(tokens) > SEQ_LEN:
                tokens = tokens[:SEQ_LEN]
            else:
                # Pad with zeros
                tokens = tokens + [0] * (SEQ_LEN - len(tokens))

            current_batch.append(tokens)
            current_length += 1

            if current_length == BATCH_SIZE or title == files[-1][0]:
                # Convert to tensor
                batch = torch.tensor(current_batch, dtype=torch.long)
                yield (current_batch, batch)
                current_batch = []
                current_length = 0


def main():
    data_dir = Path("data/wikitext-2")
    cache_dir = Path("cache/wikitext-2")
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Find text files
    train_files = list(data_dir.glob("wiki.*.raw"))
    print(f"Found {len(train_files)} training files")

    # Create dataset
    dataset = WikiTextDataset(data_dir, cache_dir, split="train")
    batch_iter = dataset.get_batch_iterator(train_files)

    # Count tokens
    total_tokens = 0
    num_batches = 0
    for batch, _ in batch_iter:
        total_tokens += batch.numel()
        num_batches += 1

    print(f"Total tokens: {total_tokens:,}")
    print(f"Total batches: {num_batches}")
    print(f"Estimated epochs: {total_tokens / (num_batches * BATCH_SIZE * SEQ_LEN):.1f}")


if __name__ == "__main__":
    main()
