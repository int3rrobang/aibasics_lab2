#!/usr/bin/env python3
"""Reproduce length-only, word-slice, and per-turn bookend ablations on FineEnvs reasoning.

Reads:
  - accent-probe/lab3/data/fineenvs/fineenvs_final_full.csv
  - accent-probe/lab3/data/fineenvs/parquet/{claude-code,codex}-*.parquet (for per-turn sections)

Run:
  uv run --with pandas --with pyarrow --with scikit-learn python accent-probe/lab3/scripts/reasoning_bookends_logreg.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "fineenvs"
CSV_PATH = DATA_DIR / "fineenvs_final_full.csv"
_PARQUET_CANDIDATES = [
    DATA_DIR / "parquet",
    Path(__file__).resolve().parents[2] / "accent-probe" / "lab3" / "data" / "fineenvs" / "parquet",
]
PARQUET_DIR = next((p for p in _PARQUET_CANDIDATES if p.exists() and any(p.glob("claude-code-*.parquet"))), DATA_DIR / "parquet")

FENCED = re.compile(r"```.*?```", re.DOTALL)
INLINE = re.compile(r"`[^`]*`")
PATHS = re.compile(r"(?:/[\w.\-+~]+)+/?|\b[\w.\-+~]*\/[\w.\-+~/]+\b")
WS = re.compile(r"\s+")

TERMS = [
    "claude", "codex", "anthropic", "openai", "mini-swe-agent", "minisweagent",
    "apply_patch", "exec_command", "write_stdin", "todowrite", "multiedit",
    "notebookedit", "webfetch", "websearch", "bash", "grep", "glob",
    "read", "edit", "write", "ls", "cat", "python",
]
TERM_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in TERMS) + r")\b", re.I)
MD_RE = re.compile(r"[*`#>|\-_]")


def clean(text: str) -> str:
    text = FENCED.sub(" ", str(text or ""))
    text = INLINE.sub(" ", text)
    text = PATHS.sub(" ", text)
    return WS.sub(" ", text).strip()


def strip_strict(text: str) -> str:
    s = TERM_RE.sub(" ", str(text or ""))
    s = MD_RE.sub(" ", s)
    return WS.sub(" ", s).strip()


def grouped_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    tasks = df[["task_id"]].drop_duplicates().reset_index(drop=True)
    tvi, tei = next(
        GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(tasks, groups=tasks.task_id)
    )
    tv, te = tasks.iloc[tvi], tasks.iloc[tei]
    tri, vai = next(
        GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(tv, groups=tv.task_id)
    )
    mapping = (
        {t: "train" for t in tv.iloc[tri].task_id}
        | {t: "val" for t in tv.iloc[vai].task_id}
        | {t: "test" for t in te.task_id}
    )
    out = df.copy()
    out["split"] = out.task_id.map(mapping)
    return out


def make_tfidf() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])


def eval_text_logreg(tr_x: list[str], tr_y, te_x: list[str], te_y) -> tuple[float, float]:
    vec = make_tfidf()
    xtr = vec.fit_transform(tr_x)
    xte = vec.transform(te_x)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    clf.fit(xtr, tr_y)
    pred = clf.predict(xte)
    return accuracy_score(te_y, pred), f1_score(te_y, pred, average="macro")


def load_binary_csv() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df = df[df.harness.isin(["claude-code", "codex"])].copy()
    df = df[df.reasoning.fillna("").str.strip().ne("")].copy()
    counts = df.groupby("task_id").harness.nunique()
    df = df[df.task_id.isin(counts[counts == 2].index)].copy()
    return grouped_split(df)


def run_length_baselines(df: pd.DataFrame) -> None:
    tr, te = df[df.split == "train"], df[df.split == "test"]
    for col in ("final", "mid", "reasoning"):
        wcol = f"{col}_words"
        if wcol not in df.columns:
            df[wcol] = df[col].fillna("").str.split().str.len()
    tr, te = df[df.split == "train"], df[df.split == "test"]

    print("\n=== 1. Length-Only Baselines (log1p word counts) ===")
    configs = [
        ("reasoning_words", ["reasoning_words"]),
        ("final_words", ["final_words"]),
        ("3_channel_word_counts", ["final_words", "mid_words", "reasoning_words"]),
    ]
    for name, cols in configs:
        xtr = np.log1p(tr[cols].to_numpy())
        xte = np.log1p(te[cols].to_numpy())
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        clf.fit(xtr, tr.harness)
        pred = clf.predict(xte)
        acc = accuracy_score(te.harness, pred)
        f1 = f1_score(te.harness, pred, average="macro")
        print(f"  {name:24s} | acc={acc:.4f} | f1={f1:.4f}")


def slice_words(text: str, mode: str) -> str:
    w = str(text or "").split()
    if mode == "full":
        return " ".join(w)
    if mode.startswith("first_"):
        k = int(mode.split("_")[1])
        return " ".join(w[:k])
    if mode.startswith("last_"):
        k = int(mode.split("_")[1])
        return " ".join(w[-k:])
    if mode.startswith("bookends_"):
        k = int(mode.split("_")[1])
        return " ".join(w[:k] + w[-k:]) if len(w) > 2 * k else " ".join(w)
    if mode.startswith("middle_"):
        k = int(mode.split("_")[1])
        if len(w) <= k:
            return " ".join(w)
        start = (len(w) - k) // 2
        return " ".join(w[start : start + k])
    if mode.startswith("trim_"):
        k = int(mode.split("_")[1])
        return " ".join(w[k:-k]) if len(w) > 2 * k else ""
    raise ValueError(mode)


def run_word_slices(df: pd.DataFrame) -> None:
    tr, te = df[df.split == "train"], df[df.split == "test"]
    modes = [
        ("first 16w", "first_16"),
        ("first 32w", "first_32"),
        ("first 64w", "first_64"),
        ("first 128w", "first_128"),
        ("last 16w", "last_16"),
        ("last 32w", "last_32"),
        ("last 64w", "last_64"),
        ("last 128w", "last_128"),
        ("last 256w", "last_256"),
        ("first 16w + last 16w", "bookends_16"),
        ("first 32w + last 32w", "bookends_32"),
        ("first 64w + last 64w", "bookends_64"),
        ("middle 64w", "middle_64"),
        ("middle 128w", "middle_128"),
        ("middle 256w", "middle_256"),
        ("trim +-32w ends", "trim_32"),
        ("trim +-64w ends", "trim_64"),
        ("full", "full"),
    ]
    print("\n=== 2. Word-Slice Sweep (reasoning only) ===")
    for label, mode in modes:
        tr_base = [slice_words(t, mode) for t in tr.reasoning]
        te_base = [slice_words(t, mode) for t in te.reasoning]
        ba, bf = eval_text_logreg(tr_base, tr.harness, te_base, te.harness)

        tr_str = [strip_strict(x) for x in tr_base]
        te_str = [strip_strict(x) for x in te_base]
        sa, sf = eval_text_logreg(tr_str, tr.harness, te_str, te.harness)
        print(f"  {label:22s} | base={ba:.4f} (f1={bf:.4f}) | strict={sa:.4f} (f1={sf:.4f})")


def reasoning_of(msg: dict) -> str | None:
    for key in ("reasoning_content", "reasoning"):
        v = msg.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return None


def pick_canonical(roots: list[dict]) -> dict:
    agents = [r for r in roots if r.get("role") == "agent"]
    pool = agents or roots
    return max(pool, key=lambda r: (len(r.get("messages", [])), len(json.dumps(r))))


def load_turn_parts(df: pd.DataFrame) -> pd.DataFrame:
    import pyarrow.parquet as pq

    wanted = set(zip(df.task_id, df.harness, df.rollout_id))
    records = {}
    for harness in ("claude-code", "codex"):
        for shard_path in sorted(PARQUET_DIR.glob(f"{harness}-*.parquet")):
            table = pq.read_table(shard_path)
            cols = table.to_pydict()
            for i in range(table.num_rows):
                key = (cols["task_id"][i], harness, cols["rollout_id"][i])
                if key not in wanted:
                    continue
                roots = json.loads(cols["conversations_json"][i])
                canon = pick_canonical(roots)
                asst = [m for m in canon.get("messages", []) if m.get("role") == "assistant"]
                parts = [clean(r) for m in asst if (r := reasoning_of(m))]
                parts = [p for p in parts if p]
                records[key] = parts

    out = df.copy()
    out["parts"] = [records.get((r.task_id, r.harness, r.rollout_id), []) for r in out.itertuples()]
    return out


def top_ngrams(texts: list[str], y, label_pos: str = "codex", n: int = 12) -> None:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    clf.fit(x, y)
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    if clf.classes_[1] != label_pos:
        coefs = -coefs
    neg_idx = np.argsort(coefs)[:n]
    pos_idx = np.argsort(coefs)[-n:][::-1]
    print("    claude-code (-):", [(names[i], round(float(coefs[i]), 2)) for i in neg_idx])
    print("    codex       (+):", [(names[i], round(float(coefs[i]), 2)) for i in pos_idx])


def run_turn_bookends(df: pd.DataFrame) -> None:
    if not PARQUET_DIR.exists() or not any(PARQUET_DIR.glob("claude-code-*.parquet")):
        print("\n=== 3. Per-Turn Bookend Sections ===")
        print(f"  Skipped: parquet shards not found in {PARQUET_DIR}. Run fetch_fineenvs.py to include them.")
        return

    tdf = load_turn_parts(df)
    tr, te = tdf[tdf.split == "train"], tdf[tdf.split == "test"]

    def bookends_each_mid(parts: list[str]) -> str:
        chunks = []
        for p in parts[1:-1]:
            w = p.split()
            chunks.append(" ".join(w[:16] + w[-16:]) if len(w) > 32 else p)
        return " ".join(chunks)

    slices = [
        ("turn 0 (pre-tool-1)", lambda p: p[0] if p else ""),
        ("last turn (post-final-tool)", lambda p: p[-1] if p else ""),
        ("turn 0 + last turn", lambda p: f"{p[0]} {p[-1]}" if len(p) >= 2 else " ".join(p)),
        ("turn 1 (2nd reas section)", lambda p: p[1] if len(p) > 2 else ""),
        ("turn -2 (penultimate)", lambda p: p[-2] if len(p) > 2 else ""),
        ("middle turns (1..-2 concat)", lambda p: " ".join(p[1:-1])),
        ("middle turns (bookends 16+16)", bookends_each_mid),
        ("turn 0 + mid + last (full)", lambda p: " ".join(p)),
    ]
    print("\n=== 3. Per-Turn Bookend Sections ===")
    for name, fn in slices:
        tr_b = [fn(p) for p in tr.parts]
        te_b = [fn(p) for p in te.parts]
        ba, bf = eval_text_logreg(tr_b, tr.harness, te_b, te.harness)

        tr_s = [strip_strict(x) for x in tr_b]
        te_s = [strip_strict(x) for x in te_b]
        sa, sf = eval_text_logreg(tr_s, tr.harness, te_s, te.harness)
        print(f"  {name:30s} | base={ba:.4f} (f1={bf:.4f}) | strict={sa:.4f} (f1={sf:.4f})")

    # Single middle turn & trace-mean over middle turns (strict)
    tr_mid = [(strip_strict(p), r.harness) for r in tr.itertuples() for p in r.parts[1:-1] if strip_strict(p)]
    te_mid = [(strip_strict(p), r.harness, r.Index) for r in te.itertuples() for p in r.parts[1:-1] if strip_strict(p)]
    vec = make_tfidf()
    xtr = vec.fit_transform([x[0] for x in tr_mid])
    xte = vec.transform([x[0] for x in te_mid])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    clf.fit(xtr, [x[1] for x in tr_mid])
    pred = clf.predict(xte)
    probs = clf.predict_proba(xte)[:, list(clf.classes_).index("codex")]
    print(
        f"  {'single middle turn (strict)':30s} | n_train={len(tr_mid)} n_test={len(te_mid)} "
        f"| acc={accuracy_score([x[1] for x in te_mid], pred):.4f}"
    )

    mid_df = pd.DataFrame({"idx": [x[2] for x in te_mid], "p": probs})
    trace_p = te.index.map(mid_df.groupby("idx")["p"].mean()).fillna(0.5)
    trace_pred = np.where(trace_p >= 0.5, "codex", "claude-code")
    print(f"  {'trace-mean middle turns':30s} | acc={accuracy_score(te.harness, trace_pred):.4f}")

    print("\n=== 4. Top Strict Word 1-2-grams in Bookend Turns ===")
    print("  TURN 0 (opening):")
    top_ngrams([strip_strict(p[0] if p else "") for p in tr.parts], tr.harness)
    print("  LAST TURN (closing):")
    top_ngrams([strip_strict(p[-1] if p else "") for p in tr.parts], tr.harness)


def main() -> None:
    df = load_binary_csv()
    print(f"Loaded binary reasoning dataset: rows={len(df)}, tasks={df.task_id.nunique()}")
    print("Split counts:", df.groupby("split").size().to_dict())
    run_length_baselines(df)
    run_word_slices(df)
    run_turn_bookends(df)


if __name__ == "__main__":
    main()
