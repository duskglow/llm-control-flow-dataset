"""Stage 1: Residual-stream activation collection with resumable disk sharding."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from axis_scout.config import ScoutConfig
from axis_scout.corpus import CorpusChunk, load_corpus
from axis_scout.io_utils import (
    ensure_dir,
    read_json,
    read_jsonl,
    try_write_parquet,
    utc_now_iso,
    write_json_atomic,
    write_jsonl_atomic,
)

logger = logging.getLogger(__name__)

_CLAUSE_PUNCT = set(".,;:!?—–-)\"'\n")


def resolve_model_source(model_arg: str) -> str:
    """Allow passing a HF Hub ID, a local model directory, or a direct .safetensors path."""
    p = Path(model_arg)
    if p.is_file() and p.suffix == ".safetensors":
        return str(p.parent)
    return model_arg


def resolve_num_layers(model_config: Any) -> int:
    """Extract transformer layer count from a Hugging Face model config."""
    for attr in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        val = getattr(model_config, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    raise ValueError(
        "Could not determine number of hidden layers from model config. "
        "Please pass --layer explicitly."
    )


def resolve_target_layer(model_config: Any, requested_layer: int | None) -> int:
    """Resolve target layer index (defaults to ~50% depth: num_layers // 2)."""
    n_layers = resolve_num_layers(model_config)
    if requested_layer is None:
        return n_layers // 2
    layer = requested_layer if requested_layer >= 0 else n_layers + requested_layer
    if not (0 <= layer < n_layers):
        raise ValueError(f"Requested layer {requested_layer} out of range [0, {n_layers - 1}].")
    return layer


def find_transformer_layers(model: Any) -> Sequence[Any] | None:
    """Locate the ModuleList of transformer blocks for memory-efficient forward hooking."""
    candidate_paths = (
        ("model", "layers"),          # Qwen2, Llama, Mistral, Gemma
        ("transformer", "h"),         # GPT-2, GPT-J, Falcon, Qwen1
        ("gpt_neox", "layers"),       # Pythia / GPT-NeoX
        ("model", "decoder", "layers"),  # OPT / BART
        ("transformer", "blocks"),    # MPT
        ("layers",),                  # Direct attribute
    )
    for path in candidate_paths:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            return obj
    return None


def select_token_positions(
    token_strs: Sequence[str],
    special_mask: Sequence[bool],
    strategy: str = "non_trivial",
    tokens_per_doc: int = 16,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Choose token positions within a sequence according to strategy.

    Strategies:
      - ``non_trivial``: skip special tokens and position 0; prefer tokens with
        alphanumeric content or clause-ending positions, stratified across sequence.
      - ``clause_final``: select tokens immediately before/at clause or sentence
        boundaries plus sequence end; fall back to stratified positions if sparse.
      - ``all``: keep all non-special tokens (subsampled if ``tokens_per_doc > 0``).
    """
    seq_len = len(token_strs)
    valid = [
        i for i in range(seq_len)
        if not special_mask[i] and (i > 0 or seq_len == 1)
    ]
    if not valid:
        return []

    if strategy == "all":
        candidates = valid
    elif strategy == "clause_final":
        clause_pos: list[int] = []
        for idx in valid:
            tok = token_strs[idx]
            nxt = token_strs[idx + 1] if idx + 1 < seq_len else ""
            if any(ch in _CLAUSE_PUNCT for ch in tok) or (nxt and any(ch in _CLAUSE_PUNCT for ch in nxt)):
                clause_pos.append(idx)
        if valid[-1] not in clause_pos:
            clause_pos.append(valid[-1])
        candidates = clause_pos if len(clause_pos) >= min(4, len(valid)) else valid
    else:
        # non_trivial: prefer tokens containing at least one alphanumeric char
        alnum = [i for i in valid if any(ch.isalnum() for ch in token_strs[i])]
        candidates = alnum if alnum else valid

    if tokens_per_doc <= 0 or len(candidates) <= tokens_per_doc:
        return candidates

    # Deterministic stratified selection across the sequence for broad positional spread.
    if rng is not None:
        # Divide candidates into `tokens_per_doc` roughly equal bins and pick 1 per bin.
        edges = np.linspace(0, len(candidates), tokens_per_doc + 1, dtype=int)
        chosen: list[int] = []
        for b in range(tokens_per_doc):
            lo, hi = int(edges[b]), int(edges[b + 1])
            if hi <= lo:
                continue
            pick = int(rng.integers(lo, hi))
            chosen.append(candidates[pick])
        return sorted(set(chosen))

    idxs = np.linspace(0, len(candidates) - 1, tokens_per_doc, dtype=int)
    return sorted(set(candidates[int(i)] for i in idxs))


def build_marked_context(
    text: str,
    char_start: int | None,
    char_end: int | None,
    token_str: str,
    max_window_chars: int = 420,
) -> str:
    """Highlight the exact peak token as ``[[token]]`` within a readable context window."""
    if char_start is not None and char_end is not None and 0 <= char_start < char_end <= len(text):
        # Move leading spaces outside [[...]] for readable highlighting unless token is pure whitespace.
        cs, ce = char_start, char_end
        if text[cs:ce].strip():
            while cs < ce and text[cs].isspace():
                cs += 1
        left = text[:cs]
        mid = text[cs:ce]
        right = text[ce:]
        if len(text) > max_window_chars:
            half = max_window_chars // 2
            left_trim = left[-half:]
            right_trim = right[:half]
            if len(left) > half:
                left_trim = "..." + left_trim.lstrip()
            if len(right) > half:
                right_trim = right_trim.rstrip() + "..."
            return f"{left_trim}[[{mid}]]{right_trim}"
        return f"{left}[[{mid}]]{right}"

    # Fallback when tokenizer did not provide character offsets.
    snippet = text if len(text) <= max_window_chars else text[:max_window_chars] + "..."
    needle = token_str.strip()
    if needle:
        pattern = re.compile(re.escape(needle))
        m = pattern.search(snippet)
        if m:
            return f"{snippet[:m.start()]}[[{m.group(0)}]]{snippet[m.end():]}"
    return f"{snippet} [[{token_str}]]"


def _resolve_device_and_dtype(device_pref: str, dtype_pref: str):
    import torch

    if device_pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_pref)

    if dtype_pref == "auto":
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif device.type == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32
    else:
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if dtype_pref.lower() not in dtype_map:
            raise ValueError(f"Unsupported dtype: {dtype_pref}")
        dtype = dtype_map[dtype_pref.lower()]

    return device, dtype


def _consolidate_shards(stage1_dir: Path, save_parquet: bool) -> dict[str, Any]:
    import torch

    shards_dir = stage1_dir / "shards"
    pt_shards = sorted(shards_dir.glob("shard_*.pt"))
    if not pt_shards:
        raise RuntimeError(f"No activation shards found in {shards_dir}")

    all_acts = []
    all_tok_ids = []
    all_tok_pos = []
    all_seq_len = []
    all_rel_pos = []
    all_meta: list[dict[str, Any]] = []

    for pt_path in pt_shards:
        meta_path = pt_path.with_suffix(".jsonl")
        tensors = torch.load(pt_path, map_location="cpu", weights_only=True)
        rows = read_jsonl(meta_path)
        all_acts.append(tensors["activations"])
        all_tok_ids.append(tensors["token_ids"])
        all_tok_pos.append(tensors["token_pos"])
        all_seq_len.append(tensors["seq_len"])
        all_rel_pos.append(tensors["rel_pos"])
        all_meta.extend(rows)

    bundle = {
        "activations": torch.cat(all_acts, dim=0),
        "token_ids": torch.cat(all_tok_ids, dim=0),
        "token_pos": torch.cat(all_tok_pos, dim=0),
        "seq_len": torch.cat(all_seq_len, dim=0),
        "rel_pos": torch.cat(all_rel_pos, dim=0),
    }

    act_path = stage1_dir / "activations.pt"
    tmp_pt = act_path.with_suffix(".pt.tmp")
    torch.save(bundle, tmp_pt)
    tmp_pt.replace(act_path)

    meta_path = stage1_dir / "metadata.jsonl"
    write_jsonl_atomic(meta_path, all_meta)

    parquet_written = False
    if save_parquet:
        parquet_written = try_write_parquet(stage1_dir / "metadata.parquet", all_meta)
        if not parquet_written:
            logger.warning("pyarrow not installed; skipped writing metadata.parquet.")

    return {
        "n_samples": int(bundle["activations"].shape[0]),
        "hidden_dim": int(bundle["activations"].shape[1]),
        "activations_file": act_path.name,
        "metadata_file": meta_path.name,
        "parquet_written": parquet_written,
    }


def collect_activations_from_model(
    model: Any,
    tokenizer: Any,
    chunks: Sequence[CorpusChunk],
    cfg: ScoutConfig,
    device: Any,
) -> dict[str, Any]:
    """Run Stage 1 activation collection using an already-loaded model and tokenizer.

    Separated from Hugging Face loading so tests can exercise the full forward-hook,
    sharding, resume, and consolidation pipeline with lightweight local models.
    """
    import torch

    stage1_dir = ensure_dir(cfg.stage1_dir)
    shards_dir = ensure_dir(stage1_dir / "shards")

    target_layer = resolve_target_layer(model.config, cfg.layer)
    layers = find_transformer_layers(model)

    captured: dict[str, Any] = {}
    hook_handle = None
    if layers is not None:
        def _hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            captured["hidden"] = tensor.detach()

        hook_handle = layers[target_layer].register_forward_hook(_hook)
    else:
        logger.info("Using output_hidden_states=True fallback for layer %d.", target_layer)

    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    rng = np.random.default_rng(cfg.seed)

    shard_size = max(1, cfg.shard_size)
    n_shards = (len(chunks) + shard_size - 1) // shard_size

    try:
        model.eval()
        with torch.no_grad():
            for shard_idx in range(n_shards):
                shard_pt = shards_dir / f"shard_{shard_idx:04d}.pt"
                shard_meta = shards_dir / f"shard_{shard_idx:04d}.jsonl"
                if not cfg.force and shard_pt.exists() and shard_meta.exists():
                    logger.info("Resuming Stage 1: skipping completed shard %d/%d", shard_idx + 1, n_shards)
                    continue

                shard_chunks = chunks[shard_idx * shard_size : (shard_idx + 1) * shard_size]
                shard_acts: list[Any] = []
                shard_tok_ids: list[int] = []
                shard_tok_pos: list[int] = []
                shard_seq_len: list[int] = []
                shard_rel_pos: list[float] = []
                shard_rows: list[dict[str, Any]] = []

                for b_start in range(0, len(shard_chunks), cfg.batch_size):
                    batch_chunks = shard_chunks[b_start : b_start + cfg.batch_size]
                    texts = [c.text for c in batch_chunks]

                    tok_kwargs: dict[str, Any] = {
                        "return_tensors": "pt",
                        "padding": True,
                        "truncation": True,
                        "max_length": cfg.max_seq_len,
                    }
                    use_offsets = bool(getattr(tokenizer, "is_fast", False))
                    if use_offsets:
                        tok_kwargs["return_offsets_mapping"] = True

                    encoded = tokenizer(texts, **tok_kwargs)
                    offsets_batch = encoded.pop("offset_mapping", None)
                    input_ids = encoded["input_ids"].to(device)
                    attention_mask = encoded["attention_mask"].to(device)

                    captured.clear()
                    if hook_handle is not None:
                        _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                        hidden = captured["hidden"]
                    else:
                        out = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        hidden = out.hidden_states[target_layer + 1]

                    hidden_cpu = hidden.to(dtype=torch.float16, device="cpu")
                    ids_cpu = input_ids.detach().cpu().tolist()
                    mask_cpu = attention_mask.detach().cpu().tolist()
                    offsets_cpu = offsets_batch.tolist() if offsets_batch is not None else None

                    for row_i, chunk in enumerate(batch_chunks):
                        valid_indices = [k for k, m in enumerate(mask_cpu[row_i]) if int(m) == 1]
                        valid_len = len(valid_indices)
                        if valid_len == 0:
                            continue
                        row_ids = [ids_cpu[row_i][k] for k in valid_indices]
                        row_tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in row_ids]
                        row_special = [tid in special_ids for tid in row_ids]

                        positions = select_token_positions(
                            token_strs=row_tok_strs,
                            special_mask=row_special,
                            strategy=cfg.token_strategy,
                            tokens_per_doc=cfg.tokens_per_doc,
                            rng=rng,
                        )
                        if not positions:
                            continue

                        for pos in positions:
                            orig_k = valid_indices[pos]
                            char_start: int | None = None
                            char_end: int | None = None
                            if offsets_cpu is not None and orig_k < len(offsets_cpu[row_i]):
                                cs, ce = offsets_cpu[row_i][orig_k]
                                if ce > cs:
                                    char_start, char_end = int(cs), int(ce)

                            tok_str = row_tok_strs[pos]
                            marked = build_marked_context(
                                text=chunk.text,
                                char_start=char_start,
                                char_end=char_end,
                                token_str=tok_str,
                            )
                            rel_pos = float(pos) / float(max(1, valid_len - 1))

                            shard_acts.append(hidden_cpu[row_i, orig_k])
                            shard_tok_ids.append(int(row_ids[pos]))
                            shard_tok_pos.append(int(pos))
                            shard_seq_len.append(int(valid_len))
                            shard_rel_pos.append(rel_pos)
                            shard_rows.append(
                                {
                                    "doc_id": chunk.doc_id,
                                    "source": chunk.source,
                                    "token_id": int(row_ids[pos]),
                                    "token_str": tok_str,
                                    "token_pos": int(pos),
                                    "seq_len": int(valid_len),
                                    "rel_pos": round(rel_pos, 6),
                                    "char_start": char_start,
                                    "char_end": char_end,
                                    "context": chunk.text,
                                    "marked_context": marked,
                                }
                            )

                if shard_acts:
                    bundle = {
                        "activations": torch.stack(shard_acts, dim=0),
                        "token_ids": torch.tensor(shard_tok_ids, dtype=torch.long),
                        "token_pos": torch.tensor(shard_tok_pos, dtype=torch.long),
                        "seq_len": torch.tensor(shard_seq_len, dtype=torch.long),
                        "rel_pos": torch.tensor(shard_rel_pos, dtype=torch.float32),
                    }
                    tmp_pt = shard_pt.with_suffix(".pt.tmp")
                    torch.save(bundle, tmp_pt)
                    tmp_pt.replace(shard_pt)
                    write_jsonl_atomic(shard_meta, shard_rows)
                    logger.info(
                        "Stage 1 shard %d/%d saved (%d activations).",
                        shard_idx + 1,
                        n_shards,
                        len(shard_rows),
                    )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    summary = _consolidate_shards(stage1_dir, save_parquet=cfg.save_parquet)
    manifest = {
        "stage": "collect",
        "status": "complete",
        "completed_at": utc_now_iso(),
        "model": cfg.model,
        "target_layer": target_layer,
        "corpus": str(cfg.corpus),
        "n_chunks": len(chunks),
        "token_strategy": cfg.token_strategy,
        "tokens_per_doc": cfg.tokens_per_doc,
        **summary,
    }
    write_json_atomic(stage1_dir / "manifest.json", manifest)
    return manifest


def run_collect(cfg: ScoutConfig) -> dict[str, Any]:
    """Execute Stage 1 (collect), returning manifest dict. Skips if cached unless force=True."""
    stage1_dir = ensure_dir(cfg.stage1_dir)
    manifest_path = stage1_dir / "manifest.json"
    act_path = stage1_dir / "activations.pt"
    meta_path = stage1_dir / "metadata.jsonl"

    if not cfg.force and manifest_path.exists() and act_path.exists() and meta_path.exists():
        existing = read_json(manifest_path)
        if existing.get("status") == "complete":
            logger.info(
                "Stage 1 (collect) already complete (%d samples, dim=%d). Use --force to recompute.",
                existing.get("n_samples", 0),
                existing.get("hidden_dim", 0),
            )
            return existing

    if not cfg.corpus:
        raise ValueError("Stage 1 (collect) requires --corpus / config.corpus.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    chunks = load_corpus(
        corpus_path=cfg.corpus,
        text_field=cfg.text_field,
        max_chunks=cfg.max_chunks,
        min_chunk_chars=cfg.min_chunk_chars,
        max_chunk_chars=cfg.max_chunk_chars,
        seed=cfg.seed,
    )
    logger.info("Loaded %d unique corpus chunks from %s", len(chunks), cfg.corpus)

    device, dtype = _resolve_device_and_dtype(cfg.device, cfg.dtype)
    model_source = resolve_model_source(cfg.model)
    logger.info("Loading model '%s' on %s (%s)...", model_source, device, dtype)

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=dtype,
    )
    model.to(device)

    return collect_activations_from_model(
        model=model,
        tokenizer=tokenizer,
        chunks=chunks,
        cfg=cfg,
        device=device,
    )
