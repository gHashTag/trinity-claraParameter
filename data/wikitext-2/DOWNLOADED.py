#!/usr/bin/env python3
"""Download wikitext-2 dataset with progress tracking."""

import requests
import os
from pathlib import Path
from tqdm import tqdm


# Configuration
RAW_URL = "https://s3.amazonaws.com/research.wikitext/wikitext-2-6/wikitext-2-raw.tar.xz"
DATA_DIR = Path("data/wikitext-2")
CHUNK_SIZE = 1024 * 1024  # 1MB chunks

# Progress tracking
PROGRESS_FILE = DATA_DIR / "download_progress.json"


def load_progress():
    """Load existing download progress."""
    if PROGRESS_FILE.exists():
        import json
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"chunks_downloaded": [], "size": 0}


def save_progress(progress):
    """Save download progress."""
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)
    print(f"Progress saved: {len(progress['chunks_downloaded'])} chunks, {progress['size']} MB")


def download_with_resume():
    """Download dataset with resume capability."""
    progress = load_progress()
    chunks_downloaded = set(progress['chunks_downloaded'])

    # Get file info from server
    head_response = requests.head(RAW_URL, allow_redirects=True, timeout=30)
    total_size = int(head_response.headers.get('content-length', 0))

    print(f"Total size: {total_size / (1024 * 1024):.2f} MB")
    print(f"Chunks downloaded: {len(chunks_downloaded)}")

    # Calculate byte ranges
    chunk_count = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"Total chunks: {chunk_count}")

    # Download missing chunks
    for chunk_idx in range(chunk_count):
        if chunk_idx in chunks_downloaded:
            continue

        start_byte = chunk_idx * CHUNK_SIZE
        end_byte = min(start_byte + CHUNK_SIZE - 1, total_size - 1)

        # Request headers for resume
        headers = {}
        headers['Range'] = f"bytes={start_byte}-{end_byte}"

        progress_bar = tqdm(
            total=CHUNK_SIZE,
            desc=f"Chunk {chunk_idx + 1}/{chunk_count}",
            unit='B',
            leave=True
        )

        try:
            response = requests.get(
                RAW_URL,
                headers=headers,
                stream=True,
                timeout=60
            )
            response.raise_for_status()

            # Save chunk
            chunk_path = DATA_DIR / f"chunk_{chunk_idx:04d}.bin"
            with open(chunk_path, 'wb') as f:
                for chunk_data in response.iter_content(chunk_size=8192):
                    f.write(chunk_data)

            chunks_downloaded.add(chunk_idx)

            # Update progress
            if (chunk_idx + 1) % 10 == 0:
                progress['size'] = ((chunk_idx + 1) * CHUNK_SIZE) / (1024 * 1024)
                save_progress(progress)

            progress_bar.update(1)
            progress_bar.close()

            print(f"  Chunk {chunk_idx + 1} saved")

        except Exception as e:
            print(f"Error downloading chunk {chunk_idx}: {e}")
            # Save partial progress
            progress['chunks_downloaded'].add(chunk_idx)
            progress['size'] = (len(progress['chunks_downloaded']) * CHUNK_SIZE) / (1024 * 1024)
            save_progress(progress)
            continue

    # Merge chunks
    print("\nMerging chunks into single file...")
    chunk_files = sorted(DATA_DIR.glob("chunk_*.bin"))

    with open(RAW_URL, 'rb') as source:
        with open(DATA_DIR / "wikitext-2-raw.tar.xz", 'wb') as dest:
            # Copy chunks in order
            for chunk_path in chunk_files:
                with open(chunk_path, 'rb') as chunk_file:
                    for _ in range(100):  # Copy in 64KB blocks
                        dest.write(chunk_file.read(65536))
                        dest.flush()

            dest.flush()

    print("✓ Dataset download complete!")

    # Verify
    final_size = (DATA_DIR / "wikitext-2-raw.tar.xz").stat().st_size
    print(f"Final size: {final_size / (1024 * 1024):.2f} MB")

    # Clean up progress file
    if PROGRESS_FILE.exists():
        PROGRESS_FILE.unlink()


def main():
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "--resume":
            download_with_resume()
        elif sys.argv[1] == "--merge":
            # Merge existing chunks
            progress = load_progress()
            if not progress['chunks_downloaded']:
                print("No chunks downloaded. Run download first.")
                return

            print("Merging...")
            merge_files(progress)
        else:
            # Full download
            download_with_resume()
    else:
        # Default: full download
        download_with_resume()


def merge_files(progress):
    """Merge downloaded chunks."""
    chunk_files = sorted(DATA_DIR.glob("chunk_*.bin"))

    print(f"Found {len(chunk_files)} chunks")

    # Verify all chunks exist
    if len(chunk_files) < progress['chunks_downloaded']:
        missing = progress['chunks_downloaded'] - set([int(f.split('_')[1]) for f in chunk_files])
        print(f"Missing chunks: {missing}")
        return

    with open(RAW_URL, 'rb') as source:
        with open(DATA_DIR / "wikitext-2-raw.tar.xz", 'wb') as dest:
            # Merge all chunks
            for chunk_path in chunk_files:
                with open(chunk_path, 'rb') as chunk_file:
                    for _ in range(100):
                        dest.write(chunk_file.read(65536))
                        dest.flush()
            dest.flush()

    # Update progress
    progress['chunks_downloaded'] = set(int(f.split('_')[1]) for f in chunk_files)
    progress['size'] = progress['chunks_downloaded'] * CHUNK_SIZE
    save_progress(progress)

    print("✓ Merge complete!")
    print(f"Total merged: {len(chunk_files)} chunks")


if __name__ == "__main__":
    main()
