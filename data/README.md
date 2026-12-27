# Shareable Experiment Artifacts (`Qwen/Qwen2.5-0.5B`, Layer 12)

This directory contains lightweight, sanitized outputs from an `axis_scout` run on `Qwen/Qwen2.5-0.5B` (layer 12, 4x SAE, 3,000 chunks / 48,000 token activations), with internal endpoint URLs redacted and large binary checkpoints/shards omitted.

## Contents

- `summary.md` — Full triage summary (counts, token usage, top 15 verified axes, top 15 flagged high-coherence unnameables).
- `verified_axes_index.jsonl` — Compact index of all 341 Half-B verified axes (`axis_id`, `label`, `description`, `category`, verification metrics, and coherence stats; raw corpus excerpts omitted for size).
- `functional_labels.jsonl` — Part 1 functional ("identity + opcode" state transition) second-pass labels for flagged unnameable axes.
- `trace_why_is_the_sky_blue.md` — Per-token prefill trace on raw `"Why is the sky blue?"` with `pos 0` attention-sink masking.
- `trace_why_is_the_sky_blue_newline.md` — Same trace with `--prepend-newline` shifting the attention sink onto `\n` so `'Why'` is cleanly exposed.
- `contrast_sky_vs_grass_default.md` / `.json` — Contrastive prompt diffs for both `question_mode` (`sky/blue` vs `grass/green`) and `answer_completion` (`...because`), including shared vs. differential axes, top-10 unlabeled differential candidates, and non-sink KV ablations.
- `group_ablation_sky_vs_grass.md` / `.json` — Simultaneous 8-axis matched and cross-domain layer-12 group ablation results (KL divergence, specificity ratios, super-additivity check, and domain token probability/logit shifts).

## Reproducing Locally

```bash
pip install -e .
python build_corpus.py
axis_scout run --model Qwen/Qwen2.5-0.5B --corpus ./corpus_sample.jsonl --api-base http://localhost:8080/v1 --api-model <your-model> --out-dir ./out
```
