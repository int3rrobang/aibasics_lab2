# FineEnvs channel design

**Dataset:** `FineEnvs/qwen38-27b-harbor-rollouts`  
**Model:** Qwen3.8-27B only  
**Harnesses:** Claude Code, Codex, OpenCode (drop mini-swe-agent for the lab)  
**Rows:** 781 + 797 + 801 = **2,379 successful rollouts**  
**Tasks:** same 1,000-task source set; 400 medium, 600 hard
 
 This replaces the 8090 pooled design if we want one model, more data, and a
 reasoning channel.

## Parser audit result

Full parser run (`prepare_fineenvs.py`) gives:

- **2,379 rows**, **873 unique tasks**.
- 3-way task overlap: **707 tasks**.
- CC + Codex overlap: **747 tasks**.
- Reasoning valid at 64w: **1,473** — CC 740, Codex 733.
- Final valid at 64w: **276** — CC 163, Codex 108, **OpenCode 5**.
- Mid valid at 64w: **444** — CC 192, Codex 232, OpenCode 20.

MSA extension:

- Total rows: **2,388** (CC 781, Codex 797, MSA 810).
- 3-way overlap: **719 tasks**.
- Final valid64: **307** — CC 163, Codex 108, MSA 36.
- Mid valid64: **586** — CC 192, Codex 232, MSA 162.

**The three-way final channel is dead at 64 words.** OpenCode finals are
typically one short sentence, so only 5 survive; MSA final adds 36, still
unusable.

**Candidate three-way endpoint:** CC / Codex / MSA **mid-assistant**: 586 rows,
class balance 192 / 232 / 162, 365 tasks. MSA mid is materially better than
OpenCode mid (162 vs 20 rows).

But row count is not enough: see the matched-task audit below.

Binary reasoning CC vs Codex is a matched 64-word comparison (1,473 rows), but
its baseline is near chance, so it is not the headline.

### Full-final result

The 64-word filter was the problem for final, not the final text.

Using the **full cleaned final message** and matched tasks:

- 2,157 rows, 719 tasks, exactly 719 per harness.
- One grouped 64/16/20 split: 1,380 train / 345 val / 432 test.
- LogReg word+char: test **0.8125 accuracy, 0.8137 macro-F1**.
- Length-only baseline: **0.419 accuracy, 0.4009 macro-F1**.
- Train accuracy 0.988; validation 0.768; test 0.813.

So the full final is **not** semantically empty. The 64-word filter was selecting
the unusual long finals and discarding the normal short ones.

**New primary:** full-final 3-way, CC / Codex / MSA.

### Reasoning-length control

Binary CC vs Codex, same grouped split:

| Budget | Rows | Tasks | Test acc | Test macro-F1 | Length-only |
|---|---:|---:|---:|---:|---:|
| 64w | 1,324 | 662 | 0.534 | 0.534 | 0.534 |
| 128w | 1,012 | 506 | 0.515 | 0.515 | 0.525 |
| 256w | 656 | 328 | 0.523 | 0.523 | 0.447 |
| 512w | 382 | 191 | 0.551 | 0.551 | 0.462 |
| **full** | **1,494** | **747** | **0.677** | **0.677** | **0.533** |

Longer fixed windows do **not** recover the signal. Full reasoning does, above
the length-only baseline. The signal is distributed across the reasoning text,
not concentrated in a 64/128/256/512-word slice.

### Decisive matched-task audit

Task coverage after 64-word filtering is much worse than the row counts imply:

| CSV | Rows | Tasks | Tasks with all classes | Verdict |
|---|---:|---:|---:|---|
| final 64w 3-way | 307 | 247 | **4** | meaningless as 3-way |
| **final full 3-way** | **2,157** | **719** | **719** | **viable** |
| mid 64w 3-way | 586 | 365 | **49** | task-confounded |
| final binary CC/Codex | 271 | 230 | **41** | not matched |
| reasoning binary CC/Codex | 1,473 | 811 | **662** | matched, but chance at 64w |

`GroupKFold` prevents the same task from leaking across folds, but it cannot
create matched tasks. With 193/365 mid tasks appearing under only one harness,
the 3-way classifier can learn task identity rather than harness identity.

**Therefore:** do not train on the 64-word final or mid CSVs. The valid
three-way plan is the **full-final** CSV: 719 matched tasks, 2,157 rows.

Reasoning is still a matched binary null result at 64w. Keep it as a control,
not the headline.

## Verified access and schema

Checked via the public parquet conversion endpoint; `hf auth whoami` is not
logged in, but the parquet shards are reachable. One shard per harness:

- Claude Code: 13 rows
- Codex: 29 rows
- OpenCode: 33 rows

The Parquet schema is 21 columns. The useful ones are:

- `task_id`, `difficulty`, `harness`, `rollout_id`
- `conversations_json` — a JSON string containing a list of conversation roots
- `trace_paths`, `artifact_path`, `artifact_member`
- `training_turns` — nested model-call records; **do not use as examples**

### Important schema correction

`conversations_json` is not a flat message list:

```text
[
  { "root_id": "...", "role": "agent", "n_turns": 4, "messages": [...] },
  { "root_id": "...", "role": "auxiliary", "n_turns": 4, "messages": [...] }
]
```

- Use the **`role == "agent"` root**, not the `auxiliary` root.
- Claude rows often have **4–16 agent roots**. Manual inspection shows these
  are **cumulative snapshots of the same conversation**, not independent
  subagents: the roots have message counts like 3, 5, 7, 9, 11 and the longer
  root contains the earlier turns.
- Codex usually has one root; OpenCode has one agent + one auxiliary.
- For a lab, choose the **longest agent root** by assistant text and record
  `root_id`; skip auxiliary roots. Do not concatenate snapshots.
- Report how many roots were skipped.

### Reasoning is harness-specific

The message field is not uniform:

| Harness | Reasoning field | Non-empty in sampled shard |
|---|---|---|
| Claude Code | `reasoning_content` | yes |
| Codex | `reasoning_content` | yes |
| OpenCode | `reasoning` | **empty** |
| mini-swe-agent | `reasoning` | **empty** (42 keys, 0 non-empty) |

OpenCode had 33 `reasoning` keys and **0 non-empty** values in the sampled
shard. This means the **reasoning channel is only available for Claude Code vs
Codex**, not three-way with OpenCode.

### Final message

The last assistant message is often a tool call with `content: None`. Do not
use “last assistant message” blindly. Define:

> `final` = last assistant message in the canonical root whose `content` is a
> non-empty string.

Claude Code especially needs this rule.

### Manual sanity check

Sampled one row per harness from the final parquet shard:

- **Codex** `0041_...`: one root, 14 assistant messages, 9 non-empty
  `reasoning_content`; reasoning is coherent; final report says the answer was
  written to `/workdir/answer.txt`.
- **Claude Code** `0106_...`: five agent roots with message counts
  `3, 5, 7, 9, 11`; they are cumulative snapshots of the same conversation.
  Longest root has the complete trajectory and a real final answer.
- **OpenCode** `0076_...`: one auxiliary title-generation root plus one agent
  root; three assistant messages are empty tool-call turns; `reasoning` is
  empty; final content is a real answer.
- **mini-swe-agent** `0075_...`: one root, four normal assistant messages,
  no reasoning; final answer is real.

Content is sane. The traps are structural: root snapshots, empty tool-call
content, and harness-specific reasoning fields.

### Channel availability summary

| Channel | Claude Code | Codex | OpenCode |
|---|---|---|---|
| `reasoning` | yes | yes | **no** |
| `mid_assistant` | yes | yes | **sparse** |
| `final` | yes | yes | yes |

Channel coverage in the sampled shards:

| Harness | Rows | Has mid | Has final | Has reasoning |
|---|---:|---:|---:|---:|
| Claude Code | 13 | 8 | 13 | 13 |
| Codex | 29 | 26 | 29 | 29 |
| OpenCode | 33 | **5** | 33 | **0** |
| mini-swe-agent | 42 | 38 | 42 | 0 |

OpenCode assistant-content counts in the sample: 20 rows have one non-empty
assistant message, 8 have two, 5 have three. So `mid_assistant` is missing for
most OpenCode rows.

**Consequence:** primary is **CC / Codex / MSA mid** (586 rows). Reasoning is
binary CC vs Codex (1,473). Final is exploratory only.

## Remaining checks

Access and schema are verified. Still check:

1. Task IDs overlap across all three harness configs.
2. Canonical-root counts: how many Claude rows have multiple agent roots, and
   how much text is lost by taking only the longest.
3. Retained `n` per harness/channel after the 64-word filter.
4. License: dataset is marked private with no public redistribution right.
   Use locally; do not upload the data.

Do not use `training_turns` as examples; they are model-call records, not
independent rollouts.

## Unit of analysis

- One row = one successful rollout.
- Never treat `training_turns` as independent examples.
- Keep all messages/turns of a rollout together.
- Use the **longest `role == "agent"` root**; skip `auxiliary` roots and record
  how many roots were skipped.
- Partition by `task_id` across harnesses when making folds.

## Three channels

For each rollout, extract:

### 1. `reasoning`

All non-empty `reasoning_content` in the canonical root.

**Only Claude Code and Codex have this.** OpenCode uses a `reasoning` field but
it was empty in the sampled shard. Therefore the reasoning channel is a
**binary Claude Code vs Codex** experiment, not a three-way channel.

### 2. `mid_assistant`

Assistant prose between the first and final **non-empty-content** assistant
messages:

- drop the first non-empty assistant message (usually an opener/plan);
- drop the final non-empty assistant message (final report/summary);
- concatenate the remaining assistant messages.

If there are fewer than three assistant messages, `mid_assistant` is empty.
Report missing counts per harness.

### 3. `final`

The last assistant message in the canonical root whose `content` is a non-empty
string. This is a positional proxy, not a verified final report. Claude Code
often ends with a tool-call message whose `content` is `None`; do not use it.

## Cleaning

Use the same cleaning for all channels:

- remove fenced code, inline code, and paths;
- collapse whitespace;
- do **not** remove markdown, truncation markers, harness names, or tool
  vocabulary in the primary benchmark;
- optionally run a `strict` variant as an ablation.

Do not treat the text as clean causal evidence. This is content-cleaned,
channel-separated assistant text.

## Windows

Primary:

- one random contiguous **64-word window** per rollout per channel;
- stable per-run seed;
- record `window_start`, `n_words_source`, `valid_64`.

Only keep rollouts where the channel has at least 64 words. Report retained
counts per `(harness, channel)`. Do not pad short channels.

Reasoning extension:

- reasoning is much longer than mid/final;
- take up to **4 non-overlapping 64-word chunks** per rollout;
- train on chunks, aggregate to run level by mean class probability;
- all chunks from a task stay in the same fold.

Do not compare the 4-chunk reasoning result directly to one-window mid/final.
Label it as a separate robustness setting.

## Splits

Primary: **one grouped 64/16/20 split by `task_id`**.

- 2,157 full-final rows → **1,380 train / 345 validation / 432 test**;
  460 / 115 / 144 tasks.
- All rows for a task stay in one split.
- Fixed seed 42.
- This is a lab, not a paper; a single grouped holdout is enough.
- Five-fold GroupKFold is optional if we want mean ± std; it is not required.

## Models

Primary: **three-way full-final on CC / Codex / MSA**.

1. Multinomial Naive Bayes on TF-IDF — low complexity.
2. Logistic Regression on word + char TF-IDF — medium complexity.
3. DeBERTa-v3-base — high complexity.

Secondary: binary reasoning CC vs Codex (1,473 rows). Baseline is near chance at
64 words, so keep it as a negative/control result.

DeBERTa settings:

| Setting | Value |
|---|---|
| Max length | 256 tokens |
| Batch size | 16 |
| Epochs | 3 |
| LR | 2e-5 |
| Weight decay | 0.01 |
| Seeds | 1 |
| Precision | bf16 on A100, fp16 otherwise |

Full final messages are longer than 64 words; 256 tokens covers the observed
range. Use 128 only for the reasoning control.

That is **one DeBERTa fine-tune** on the full-final 3-way task, plus NB/LogReg,
and an optional DeBERTa on reasoning. It fits comfortably in a 30–60 minute A100
run.

## Metrics

Per channel and model:

- accuracy;
- macro-F1;
- per-harness precision/recall/F1;
- confusion matrix;
- train time;
- inference ms/100;
- DeBERTa parameter count;
- task-bootstrap 95% CI by task.

Also report:

- retained `n` per channel/harness;
- channel missingness;
- successful-only selection;
- structural-only and length-only baselines.

## Expected comparison

| Channel | Comparison | Rows / tasks | Role |
|---|---|---:|---|
| final full | CC / Codex / MSA | 2,157 / 719 | **Primary** |
| reasoning 64w | Claude Code vs Codex | 1,473 / 662 | Control; near chance |
| final 64w | CC / Codex / MSA | 307 / 4 | Invalid |
| mid 64w | CC / Codex / MSA | 586 / 49 | Invalid |

Full-final LogReg baseline: test **0.8125 / 0.8137**; length-only **0.419 /
0.4009**.

## Claims

Safe:

> Among successful Qwen3.8-27B rollouts on the same tasks, Claude Code vs Codex
> is predictable from fixed 64-word reasoning windows. Final and mid channels
> are too short/sparse at 64 words to support a well-powered three-way result.

Not safe:

> This is pass@1 performance.
>
> This generalizes to failed rollouts.
>
> This proves distillation.
>
> This is a universal harness signature across models.

## Fallback

If FineEnvs access or reasoning parsing fails:

1. `kaitchup/DeepSWE1.1` — Apache-2.0, 791 trajectories, 113 tasks, CC/MSA/Pi;
   smaller, but license-safe.
2. `nvidia/Open-SWE-Traces` — huge, reasoning, five harnesses, but no Codex and
   98 GB.
3. Stay on 8090 — public, prepared, no reasoning, 40 tasks.
