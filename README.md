# `axis_scout`

Unsupervised discovery and split-half verified auto-interpretation of latent semantic/pragmatic axes in a target LLM's middle-layer residual stream, using a local OpenAI-compatible API endpoint.

## Features

- **5 resumable, disk-cached pipeline stages:**
  1. `collect`: Runs `torch.no_grad()` forward passes over a JSONL/TXT file or directory of prose chunks, hooking only the target middle layer (auto-selecting `num_hidden_layers // 2` by default) and saving sharded activations + `[[token]]`-marked context windows.
  2. `extract`: Mean-centers activations, decomposes via an overcomplete Sparse Autoencoder (`--method sae`, 4x–8x hidden dim, L1 or optional Top-K, tied or untied, filtering dead `<0.1%` and saturated `>40%` latents) or fast baseline SVD (`--method svd`, top `K=256`), pre-filters structural noise (whitespace/punctuation/token-identity dominance and `|r| > 0.6` positional correlation), computes kurtosis/coherence/cross-document diversity stats, and constructs strictly document-disjoint 50/50 **Half A / Half B** splits.
  3. `label`: Prompts the local OpenAI-compatible LLM using **Half A only** to propose a <=8-word label, 1-sentence description, category, or explicit `"UNNAMEABLE"`.
  4. `verify`: Constructs a blind, score-stripped 12-item quiz (6 HIGH + 6 neutral/LOW, shuffled) from **Half B only**, sending ONLY the proposed label and description to compute balanced accuracy, F1, and Cohen's kappa.
  5. `report`: Triages axes into:
     - `labeled_verified.jsonl` (`balanced_accuracy >= 0.75`)
     - `flagged_unnameable.jsonl` (high-coherence axes that passed structural filtering and either drew `"UNNAMEABLE"` or failed Half B verification)
     - `structural_noise.jsonl`
     - `summary.md` (counts, token spend, top 15 verified axes, and top 15 flagged unnameable axes sorted by coherence/kurtosis).
- **Zero wasted tokens on re-runs:** Every API response is cached in `<out_dir>/api_cache.sqlite` keyed by `(axis_id, stage, prompt_hash)` and logged to `<out_dir>/token_usage.jsonl`.
- **Dry-run support:** Pass `--max-axes 20` to sanity-check API formatting and token spend before a full sweep.

## Installation

```bash
pip install -e .
# Optional Parquet export support:
pip install -e ".[parquet]"
```

## Quick Start

### End-to-end dry run (20 axes)

```bash
axis_scout run \
  --model Qwen/Qwen2.5-0.5B \
  --corpus ./my_corpus_dir \
  --max-chunks 3000 \
  --method sae \
  --api-base http://localhost:8080/v1 \
  --api-model qwen2.5-14b-instruct \
  --max-axes 20 \
  --out-dir ./out
```

### Stage-by-stage execution with `config.yaml`

Copy [config.example.yaml](config.example.yaml) to `config.yaml`, edit paths/endpoints, then run:

```bash
axis_scout collect --config config.yaml
axis_scout extract --config config.yaml
axis_scout label   --config config.yaml --max-axes 20
axis_scout verify  --config config.yaml
axis_scout report  --config config.yaml
```

Remove `--max-axes 20` and re-run `label`, `verify`, and `report` for the full sweep—the first 20 axes will be served directly from `api_cache.sqlite` at zero token cost.

### Functional State-Transition Pass & Prefill Trace

```bash
# Part 1: Re-analyze flagged_unnameable axes as identity + opcode state transitions
# (includes d_i -> RMSNorm -> W_U logit lens shifts; persists nested `functional_pass` without overwriting static labels)
axis_scout functional-label \
  --out-dir ./out \
  --api-base http://localhost:8080/v1 \
  --api-model qwen2.5-14b-instruct \
  --max-axes 50

# Part 2: Per-token prefill axis trace, Direct Logit Attribution (DLA), and KV-cache ablation check
axis_scout trace-prompt \
  --out-dir ./out \
  --prompt "Why is the sky blue?"

# Optional: prepend a dummy newline or BOS token to absorb the pos-0 attention sink
axis_scout trace-prompt --out-dir ./out --prompt "Why is the sky blue?" --prepend-newline

# Contrastive diff mode (defaults to question-mode + answer-completion sky vs grass pairs)
axis_scout contrast-prompts --out-dir ./out
```

## Output Layout

```text
out/
├── api_cache.sqlite            # Persistent cache keyed by (axis_id, stage, prompt_hash)
├── token_usage.jsonl           # Per-call token log across stages
├── stage1_collect/             # activations.pt, metadata.jsonl, shards/, manifest.json
├── stage2_extract/             # axes.jsonl, mean_activation.npy, sae_weights.pt or svd_components.npy
├── stage3_label/               # labels.jsonl, manifest.json
├── stage4_verify/              # verifications.jsonl, manifest.json
├── labeled_verified.jsonl      # Half-B verified axes
├── flagged_unnameable.jsonl    # High-coherence unnameable/unverified axes for manual inspection
├── structural_noise.jsonl      # Filtered positional/orthographic/token-identity axes
└── summary.md                  # Human-readable triage report
```
