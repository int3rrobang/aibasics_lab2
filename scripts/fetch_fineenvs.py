#!/usr/bin/env python3
"""Reproducibly fetch FineEnvs trajectory finals to a local CSV.

Dataset: FineEnvs/qwen38-27b-harbor-rollouts
Uses the public parquet conversion shards, records the repo SHA and per-shard
SHA-256, and writes one row per successful rollout.

No Hugging Face login is required for the public parquet endpoint.
No artifact tarballs are downloaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

REPO = "FineEnvs/qwen38-27b-harbor-rollouts"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/refs%2Fconvert%2Fparquet"
API = f"https://huggingface.co/api/datasets/{REPO}"
SHARDS = 13
FENCED = re.compile(r"```.*?```", re.DOTALL)
INLINE = re.compile(r"`[^`]*`")
PATHS = re.compile(r"(?:/[\w.\-+~]+)+/?|\b[\w.\-+~]*\/[\w.\-+~/]+\b")
WS = re.compile(r"\s+")


def clean(text: str) -> str:
    text = FENCED.sub(" ", text)
    text = INLINE.sub(" ", text)
    text = PATHS.sub(" ", text)
    return WS.sub(" ", text).strip()


def content(msg) -> str | None:
    c = msg.get("content")
    return c if isinstance(c, str) and c.strip() else None


def reasoning(msg) -> str | None:
    for key in ("reasoning_content", "reasoning"):
        v = msg.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return None


def canonical(roots):
    agents = [r for r in roots if r.get("role") == "agent"]
    pool = agents or roots
    best = max(pool, key=lambda r: (len(r.get("messages", [])), sum(
        len(str(m.get(k) or ""))
        for m in r.get("messages", []) if m.get("role") == "assistant"
        for k in ("content", "reasoning_content", "reasoning"))))
    return best, len(roots) - 1


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fineenvs-repro/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def get_repo_sha() -> str | None:
    try:
        meta = json.loads(fetch(API))
        return meta.get("sha")
    except Exception:
        return None


def shard_bytes(harness: str, shard: int, cache: Path, force: bool) -> tuple[bytes, str, str]:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{harness}-{shard:04d}.parquet"
    url = f"{BASE}/{harness}/train/{shard:04d}.parquet"
    if force or not path.exists():
        path.write_bytes(fetch(url))
    raw = path.read_bytes()
    return raw, url, hashlib.sha256(raw).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fineenvs/fineenvs_final_full.csv")
    ap.add_argument("--cache-dir", default="data/fineenvs/parquet")
    ap.add_argument("--harnesses", nargs="+", default=["claude-code", "codex", "mini-swe-agent"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    cache = Path(args.cache_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    repo_sha = get_repo_sha()
    print("repo_sha:", repo_sha)

    fields = ["run_id", "task_id", "harness", "rollout_id", "root_id",
              "root_count", "n_roots_skipped", "final", "final_words",
              "mid", "mid_words", "reasoning", "reasoning_words",
              "attempt", "correctness", "difficulty", "model",
              "source_parquet", "source_sha256"]
    rows = []
    manifest = {"repo": REPO, "repo_sha": repo_sha, "base": BASE,
                "shards": [], "rows": 0, "per_harness": {}}

    for harness in args.harnesses:
        n = 0
        for shard in range(SHARDS):
            try:
                raw, url, sha = shard_bytes(harness, shard, cache, args.force)
                table = pq.read_table(io.BytesIO(raw))
            except Exception as e:  # noqa: BLE001
                print(f"skip {harness}/{shard}: {e}")
                continue
            cols = table.to_pydict()
            for i in range(table.num_rows):
                roots = json.loads(cols["conversations_json"][i])
                canon, skipped = canonical(roots)
                msgs = canon.get("messages", [])
                asst = [m for m in msgs if m.get("role") == "assistant"]
                contents = [c for m in asst if (c := content(m))]
                final = contents[-1] if contents else ""
                mid = " ".join(contents[1:-1]) if len(contents) >= 3 else ""
                reas = " ".join(r for m in asst if (r := reasoning(m)))
                final_clean = clean(final)
                mid_clean = clean(mid)
                reas_clean = clean(reas)
                rows.append({
                    "run_id": f"{cols['task_id'][i]}::{harness}::a{cols['attempt'][i]}::{cols['rollout_id'][i][:8]}",
                    "task_id": cols["task_id"][i],
                    "harness": harness,
                    "rollout_id": cols["rollout_id"][i],
                    "root_id": canon.get("root_id", ""),
                    "root_count": len(roots),
                    "n_roots_skipped": skipped,
                    "final": final_clean,
                    "final_words": len(final_clean.split()),
                    "mid": mid_clean,
                    "mid_words": len(mid_clean.split()),
                    "reasoning": reas_clean,
                    "reasoning_words": len(reas_clean.split()),
                    "attempt": cols["attempt"][i],
                    "correctness": cols["correctness"][i],
                    "difficulty": cols["difficulty"][i],
                    "model": "qwen38-27b",
                    "source_parquet": url,
                    "source_sha256": sha,
                })
                n += 1
            manifest["shards"].append({"harness": harness, "shard": shard,
                                       "url": url, "sha256": sha, "rows": table.num_rows})
        manifest["per_harness"][harness] = n

    rows.sort(key=lambda r: (r["task_id"], r["harness"], r["rollout_id"]))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    manifest["rows"] = len(rows)
    (out.parent / "fineenvs_fetch_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("wrote", out, "rows", len(rows), "per_harness", manifest["per_harness"])


if __name__ == "__main__":
    main()
