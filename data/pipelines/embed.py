"""
Embeds every chunk in chunks.jsonl with BGE-M3 (dense vectors, 1,024 dims).

The embedded text is the chunk's `text` field: header (title, year, type,
section, acronyms) + content. Queries must later be embedded with the same
model, and normalized with text_normalize.normalize_text().

Resumable: vectors are saved in shards of SHARD_SIZE chunks under
<output_dir>/embeddings/bge-m3/. A rerun skips shards that are already done,
unless the chunk texts in them changed (each shard stores a fingerprint), so
re-chunking never leaves stale vectors behind.

Usage:
    python embed.py                    # Mac GPU if available, else CPU
    python embed.py --device cpu
    python embed.py --limit 2000       # first 2,000 chunks only, to time it
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-m3"
SHARD_SIZE = 1000


def fingerprint(ids: list, texts: list) -> str:
    """Changes whenever any chunk id or text in the shard changes."""
    h = hashlib.sha1(MODEL.encode())
    for chunk_id, text in zip(ids, texts):
        h.update(chunk_id.encode() + b"\x00" + text.encode() + b"\x00")
    return h.hexdigest()


def pick_device(requested: str) -> str:
    import torch
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Embed chunks.jsonl with BGE-M3")
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--device", default="auto", help="auto, mps or cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="only the first N chunks (timing test)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    chunks = [json.loads(line) for line in open(output_dir / "chunks.jsonl")]
    if args.limit:
        chunks = chunks[:args.limit]
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]

    shard_dir = output_dir / "embeddings" / "bge-m3"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = [(i, ids[i:i + SHARD_SIZE], texts[i:i + SHARD_SIZE]) for i in range(0, len(ids), SHARD_SIZE)]

    def shard_path(start):
        return shard_dir / f"shard_{start // SHARD_SIZE:04d}.npz"

    todo = [s for s in shards
            if not shard_path(s[0]).exists()
            or str(np.load(shard_path(s[0]))["fingerprint"]) != fingerprint(s[1], s[2])]
    print(f"{len(chunks)} chunks in {len(shards)} shards; {len(shards) - len(todo)} already done, {len(todo)} to embed")

    if todo:
        from sentence_transformers import SentenceTransformer  # slow import, only when needed
        device = pick_device(args.device)
        print(f"Device: {device}")
        model = SentenceTransformer(MODEL, device=device)
        model.max_seq_length = 1024  # children are <= ~550 tokens + header

        started = time.time()
        done = 0
        for n, (start, shard_ids, shard_texts) in enumerate(todo, 1):
            vectors = model.encode(shard_texts, batch_size=args.batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
            np.savez(shard_path(start), ids=np.array(shard_ids), vectors=vectors.astype(np.float32),
                     fingerprint=fingerprint(shard_ids, shard_texts))
            done += len(shard_ids)
            rate = done / (time.time() - started)
            remaining = sum(len(s[1]) for s in todo[n:]) / rate
            print(f"  shard {n}/{len(todo)} done · {rate:.1f} chunks/s · ~{remaining / 60:.0f} min left")

    # Remove shards beyond the current chunk count (e.g. after re-chunking to fewer chunks)
    for stale in sorted(shard_dir.glob("shard_*.npz"))[len(shards):]:
        if not args.limit:
            stale.unlink()
            print(f"  removed stale {stale.name}")

    print(f"Embeddings: {shard_dir}")
