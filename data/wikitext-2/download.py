#!/usr/bin/env python3
"""Simple wikitext-2 download using requests with chunked downloading."""

import os
import requests
import tarfile
from pathlib import Path
from tqdm import tqdm


RAW_URL = "https://s3.amazonaws.com/research.wikitext/wikitext-2-6/wikitext-2-raw.tar.xz"
DATA_DIR = Path("data/wikitext-2")
TARGET_FILE = DATA_DIR / "wikitext-2-raw.tar.xz"
CHUNK_SIZE = 1024 * 1024 * 4  # 4MB chunks


def download_with_progress():
    """Download wikitext-2 with progress tracking."""
    print(f"Downloading {RAW_URL}...")

    HEAD = requests.head(RAW_URL, allow_redirects=True, timeout=30)
    total_size = int(HEAD.headers.get('content-length', 0))
    print(f"Total size: {total_size / (1024 * 1024):.1f} MB")

    # Check if already exists and is complete
    if TARGET_FILE.exists():
        existing_size = TARGET_FILE.stat().st_size
        if existing_size == total_size:
            print("✓ File already downloaded and complete!")
            return True
        else:
            print(f"Partial file found ({existing_size / (1024*1024):.1f} MB), resuming...")

    # Streaming download
    downloaded = 0
    mode = 'ab'  # Append binary mode

    with requests.get(RAW_URL, stream=True, timeout=120) as r:
        with open(TARGET_FILE, mode=mode) as f:
            with tqdm(
                total=total_size,
                unit='B',
                desc="Downloading wikitext-2",
                leave=False
            ) as pbar:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    f.write(chunk)
                    downloaded += len(chunk)
                    pbar.update(len(chunk))

        print(f"\n✓ Download complete! {downloaded} bytes written")
        return downloaded == total_size


def extract_data():
    """Extract the .xz archive."""
    print(f"Extracting {TARGET_FILE}...")

    if not TARGET_FILE.exists():
        print(f"✗ File not found: {TARGET_FILE}")
        return False

    # Extract using tarfile (supports .xz via python-tarfile)
    try:
        with tarfile.open(TARGET_FILE, 'r:xz') as tar:
            tar.extractall(DATA_DIR)
        print("✓ Extraction complete!")
        return True
    except Exception as e:
        print(f"✗ Extraction failed: {e}")
        return False


def verify_data():
    """Verify downloaded data."""
    raw_files = list(DATA_DIR.glob("*.raw"))

    if raw_files:
        print(f"✓ Found {len(raw_files)} .raw files")
        total_size = sum(f.stat().st_size for f in raw_files)
        print(f"Total size: {total_size / (1024 * 1024):.1f} MB")
        return True
    else:
        print("✗ No .raw files found")
        return False


def main():
    # Download
    if not download_with_progress():
        print("\nDownload failed, exiting...")
        return 1

    # Extract
    if not extract_data():
        print("\nExtraction failed, exiting...")
        return 1

    # Verify
    if not verify_data():
        print("\nVerification failed, exiting...")
        return 1

    print("\n=== wikitext-2 dataset ready! ===")
    print("Next steps:")
    print("1. Build vocabulary from .raw files")
    print("2. Create train/val/test splits")
    print("3. Run baseline training")

    return 0


if __name__ == "__main__":
    main()
