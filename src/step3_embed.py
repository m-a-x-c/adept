"""ADEPT step 3: text-embed every 3-day chunk via OpenAI text-embedding-3-small.

Implements line 2 of Algorithm 1 / line 12 of Algorithm 2:
    e_{i,k}^{(j)} = g(R_{i,k}^{(j)})  in R^E   (E = 1536)

Reads `data/btc_samples_{train_val,test}.parquet`, dedupes chunks by their
SHA-256 hash (windows slide one day at a time so neighboring 15-day samples
share 12 of 15 rows -> many chunk strings repeat across samples), and calls
OpenAI in batches.

Cache: `data/embeddings.npz` -- single file, keyed by chunk hash.
Resumable: re-running skips hashes already present in the cache.

Run:
  python src/step3_embed.py
  python src/step3_embed.py --model text-embedding-3-small --batch 100
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI, RateLimitError, APIError

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "embeddings.npz"

M_CHUNKS = 5


def collect_unique_chunks(splits: list[str]) -> dict[str, str]:
    """hash -> chunk_text across all sample files."""
    out: dict[str, str] = {}
    for split in splits:
        path = DATA / f"btc_samples_{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run step2_chunk.py first")
        df = pd.read_parquet(path)
        for j in range(1, M_CHUNKS + 1):
            for h, t in zip(df[f"chunk_{j}_text_hash"], df[f"chunk_{j}_text"]):
                out[h] = t
    return out


def load_cache() -> dict[str, np.ndarray]:
    if not CACHE.exists():
        return {}
    with np.load(CACHE, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def save_cache(cache: dict[str, np.ndarray]) -> None:
    np.savez(CACHE, **cache)


def embed_batch(client: OpenAI, model: str, texts: list[str],
                max_retries: int = 5) -> list[np.ndarray]:
    """One OpenAI call, with exponential backoff on rate limits / transient errors."""
    delay = 1.0
    for attempt in range(max_retries):
        try:
            resp = client.embeddings.create(model=model, input=texts)
            return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]
        except RateLimitError:
            print(f"  rate-limited, sleeping {delay:.1f}s")
            time.sleep(delay)
            delay *= 2
        except APIError as e:
            print(f"  APIError: {e} - retry in {delay:.1f}s")
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"failed after {max_retries} retries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="text-embedding-3-small")
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set in environment")

    chunks = collect_unique_chunks(["train_val", "test"])
    cache = load_cache()
    todo = [h for h in chunks if h not in cache]
    print(f"unique chunks total:   {len(chunks)}")
    print(f"already in cache:      {len(cache)}")
    print(f"to embed this run:     {len(todo)}")

    if not todo:
        print("nothing to do")
        return

    client = OpenAI()
    n_batches = (len(todo) + args.batch - 1) // args.batch
    save_every = 10  # checkpoint every 10 batches

    for bi in range(n_batches):
        batch_hashes = todo[bi * args.batch : (bi + 1) * args.batch]
        batch_texts = [chunks[h] for h in batch_hashes]
        vecs = embed_batch(client, args.model, batch_texts)
        for h, v in zip(batch_hashes, vecs):
            cache[h] = v
        if (bi + 1) % save_every == 0 or bi == n_batches - 1:
            save_cache(cache)
            print(f"  batch {bi+1}/{n_batches} done, cache size={len(cache)}")

    save_cache(cache)
    # sanity: all chunks should now be embedded
    missing = [h for h in chunks if h not in cache]
    if missing:
        print(f"WARNING: {len(missing)} chunks still missing")
    else:
        print(f"\nall {len(chunks)} unique chunks embedded -> {CACHE}")
        dim = next(iter(cache.values())).shape[0]
        print(f"embedding dim: {dim}")


if __name__ == "__main__":
    main()
