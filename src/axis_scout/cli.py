"""Command-line interface for axis_scout."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Sequence

from axis_scout import __version__
from axis_scout.config import ScoutConfig, load_config


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: ./out).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 42).")
    parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="Recompute stage outputs even if cached on disk.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging.",
    )


def _add_collect_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face model ID or local safetensors path (default: Qwen/Qwen2.5-0.5B).",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Target middle layer index (default: auto-select ~50%% depth).",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default=None,
        help="Path to JSONL/TXT corpus file or directory of text/JSONL files.",
    )
    parser.add_argument("--text-field", type=str, default=None, help="JSONL text field (default: text).")
    parser.add_argument("--max-chunks", type=int, default=None, help="Max paragraphs/chunks to sample (default: 3000).")
    parser.add_argument("--min-chunk-chars", type=int, default=None, help="Minimum chunk character length.")
    parser.add_argument("--max-chunk-chars", type=int, default=None, help="Maximum chunk character length.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Max token sequence length per chunk.")
    parser.add_argument("--batch-size", type=int, default=None, help="Forward pass batch size.")
    parser.add_argument("--tokens-per-doc", type=int, default=None, help="Subsampled tokens per chunk.")
    parser.add_argument(
        "--token-strategy",
        choices=["non_trivial", "clause_final", "all"],
        default=None,
        help="Token position selection strategy.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device: auto, cuda, mps, or cpu.")
    parser.add_argument("--dtype", type=str, default=None, help="Model dtype: auto, float16, bfloat16, float32.")
    parser.add_argument(
        "--save-parquet",
        action="store_true",
        default=None,
        help="Also export Stage 1 metadata to Parquet (requires pyarrow).",
    )


def _add_extract_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--method",
        choices=["sae", "svd"],
        default=None,
        help="Decomposition method: sae (default) or svd.",
    )
    parser.add_argument("--sae-expansion", type=int, default=None, help="SAE hidden dim multiplier (default: 4).")
    parser.add_argument("--sae-l1-coeff", type=float, default=None, help="SAE L1 sparsity penalty.")
    parser.add_argument("--sae-topk", type=int, default=None, help="Optional Top-K activation sparsity for SAE.")
    parser.add_argument(
        "--sae-tied",
        action="store_true",
        default=None,
        help="Tie SAE decoder weights to encoder transpose.",
    )
    parser.add_argument("--sae-epochs", type=int, default=None, help="SAE training epochs.")
    parser.add_argument("--sae-batch-size", type=int, default=None, help="SAE mini-batch size.")
    parser.add_argument("--sae-lr", type=float, default=None, help="SAE learning rate.")
    parser.add_argument("--min-firing-rate", type=float, default=None, help="Minimum SAE firing rate (default: 0.001).")
    parser.add_argument("--max-firing-rate", type=float, default=None, help="Maximum SAE firing rate (default: 0.40).")
    parser.add_argument("--svd-components", type=int, default=None, help="Top-K SVD components (default: 256).")
    parser.add_argument("--pos-corr-threshold", type=float, default=None, help="Max |r| with token position before noise tag.")


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="OpenAI-compatible local endpoint URL (e.g. http://localhost:8080/v1).",
    )
    parser.add_argument("--api-model", type=str, default=None, help="Model name served by --api-base.")
    parser.add_argument("--api-key", type=str, default=None, help="API key (optional for local servers).")
    parser.add_argument("--api-timeout", type=float, default=None, help="HTTP timeout in seconds.")
    parser.add_argument("--api-temperature", type=float, default=None, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--api-max-tokens", type=int, default=None, help="Max completion tokens (default: 2048).")
    parser.add_argument(
        "--disable-thinking",
        dest="api_disable_thinking",
        action="store_true",
        default=None,
        help="Send chat_template_kwargs={enable_thinking: false} for local reasoning models.",
    )
    parser.add_argument(
        "--reasoning-effort",
        dest="api_reasoning_effort",
        type=str,
        default=None,
        help="Optional reasoning_effort value (e.g. none, low, medium, high).",
    )
    parser.add_argument(
        "--json-mode",
        dest="api_json_mode",
        action="store_true",
        default=None,
        help="Send response_format={type: json_object} to the endpoint.",
    )
    parser.add_argument(
        "--max-axes",
        type=int,
        default=None,
        help="Cap non-structural axes sent to LLM (e.g. --max-axes 20 for dry-run).",
    )


def _add_verify_report_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verify-threshold",
        type=float,
        default=None,
        help="Minimum Half B balanced accuracy to verify an axis (default: 0.75).",
    )
    parser.add_argument(
        "--min-coherence-score",
        type=float,
        default=None,
        help="Minimum coherence score for flagged_unnameable.jsonl (default: 2.0).",
    )
    parser.add_argument(
        "--min-kurtosis",
        type=float,
        default=None,
        help="Minimum excess kurtosis for flagged_unnameable.jsonl (default: 3.0).",
    )
    parser.add_argument(
        "--min-unique-docs-top30",
        type=int,
        default=None,
        help="Minimum unique documents in top-30 for flagged_unnameable.jsonl (default: 5).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axis_scout",
        description=(
            "Unsupervised discovery and split-half verified auto-interpretation "
            "of latent axes in an LLM's middle-layer residual stream."
        ),
    )
    parser.add_argument("--version", action="version", version=f"axis_scout {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_collect = subparsers.add_parser("collect", help="Stage 1: Collect residual-stream activations.")
    _add_shared_args(p_collect)
    _add_collect_args(p_collect)

    p_extract = subparsers.add_parser("extract", help="Stage 2: Decompose (SAE/SVD) and filter structural noise.")
    _add_shared_args(p_extract)
    _add_extract_args(p_extract)
    p_extract.add_argument("--device", type=str, default=None, help="Device for SAE training: auto, cuda, mps, cpu.")

    p_label = subparsers.add_parser("label", help="Stage 3: Propose labels from Half A examples only.")
    _add_shared_args(p_label)
    _add_llm_args(p_label)

    p_verify = subparsers.add_parser("verify", help="Stage 4: Blind split-half verification on Half B only.")
    _add_shared_args(p_verify)
    _add_llm_args(p_verify)
    _add_verify_report_args(p_verify)

    p_report = subparsers.add_parser("report", help="Stage 5: Triage axes and write JSONL + summary.md.")
    _add_shared_args(p_report)
    _add_llm_args(p_report)
    _add_verify_report_args(p_report)

    p_func = subparsers.add_parser(
        "functional-label",
        aliases=["functional_label"],
        help="Part 1: Functional state-transition (identity + opcode) pass on flagged/unlabelled axes.",
    )
    _add_shared_args(p_func)
    _add_llm_args(p_func)
    p_func.add_argument("--model", type=str, default=None, help="Base model ID/path for RMSNorm -> W_U logit lens.")
    p_func.add_argument("--device", type=str, default=None, help="Device for base model: auto, cuda, mps, cpu.")
    p_func.add_argument("--dtype", type=str, default=None, help="Base model dtype: auto, float16, bfloat16, float32.")
    p_func.add_argument(
        "--source",
        choices=["flagged_unnameable", "unverified", "all"],
        default="flagged_unnameable",
        help="Axis pool to process (default: flagged_unnameable).",
    )
    p_func.add_argument(
        "--axis-ids",
        type=str,
        default=None,
        help="Optional comma-separated axis IDs to target specifically (e.g. sae_03173,sae_00961).",
    )
    p_func.add_argument(
        "--skip-logit-lens",
        action="store_true",
        help="Skip computing decoder d_i -> RMSNorm -> W_U logit shifts.",
    )
    p_func.add_argument(
        "--logit-lens-topk",
        type=int,
        default=10,
        help="Number of top promoted/suppressed tokens to include in prompt (default: 10).",
    )

    p_trace = subparsers.add_parser(
        "trace-prompt",
        aliases=["trace_prompt"],
        help="Part 2: Per-token prefill axis trace, DLA, and KV-cache ablation check on a raw prompt.",
    )
    _add_shared_args(p_trace)
    p_trace.add_argument(
        "--prompt",
        type=str,
        default="Why is the sky blue?",
        help='Raw prompt to trace (default: "Why is the sky blue?").',
    )
    p_trace.add_argument("--model", type=str, default=None, help="Base model ID/path (defaults to Stage 1 manifest).")
    p_trace.add_argument("--layer", type=int, default=None, help="Target middle layer (defaults to Stage 1 manifest).")
    p_trace.add_argument("--device", type=str, default=None, help="Device: auto, cuda, mps, cpu.")
    p_trace.add_argument("--dtype", type=str, default=None, help="Model dtype: auto, float16, bfloat16, float32.")
    p_trace.add_argument("--top-k", type=int, default=5, help="Top-K firing known axes per token (default: 5).")
    p_trace.add_argument(
        "--ablate-top-k",
        type=int,
        default=3,
        help="Top-K firing known axes per token to zero-ablate for KV-cache impact check (default: 3).",
    )
    p_trace.add_argument(
        "--extra-layers",
        type=str,
        default=None,
        help="Optional comma-separated extra checkpoint layers (e.g. 6,18).",
    )
    p_trace.add_argument(
        "--no-extra-layers",
        action="store_true",
        help="Only capture the target middle layer (skip automatic early/late checkpoints).",
    )
    p_trace.add_argument(
        "--prepend-bos",
        action="store_true",
        help="Prepend BOS (or EOS fallback on models with bos_token_id=None) to absorb pos-0 sink.",
    )
    p_trace.add_argument(
        "--prepend-newline",
        action="store_true",
        help="Prepend a dummy newline token to absorb pos-0 attention sink.",
    )
    p_trace.add_argument(
        "--trace-out",
        type=str,
        default=None,
        help="Output JSON path for the full trace (default: <out-dir>/traces/trace_<slug>.json).",
    )

    p_contrast = subparsers.add_parser(
        "contrast-prompts",
        aliases=["contrast_prompts"],
        help="Contrastive diff between prompt pairs (shared vs differential axes, unlabeled diffs, KV ablations).",
    )
    _add_shared_args(p_contrast)
    p_contrast.add_argument("--prompt-a", type=str, default=None, help="First prompt (omit to run default sky/grass benchmark pairs).")
    p_contrast.add_argument("--prompt-b", type=str, default=None, help="Second prompt (requires --prompt-a).")
    p_contrast.add_argument("--pair-name", type=str, default="custom_pair", help="Label for custom prompt pair.")
    p_contrast.add_argument("--model", type=str, default=None, help="Base model ID/path (defaults to Stage 1 manifest).")
    p_contrast.add_argument("--layer", type=int, default=None, help="Target middle layer (defaults to Stage 1 manifest).")
    p_contrast.add_argument("--device", type=str, default=None, help="Device: auto, cuda, mps, cpu.")
    p_contrast.add_argument("--dtype", type=str, default=None, help="Model dtype: auto, float16, bfloat16, float32.")
    p_contrast.add_argument("--top-k", type=int, default=8, help="Top-K shared/differential known axes per table (default: 8).")
    p_contrast.add_argument(
        "--ablate-top-n",
        type=int,
        default=3,
        help="Number of top differential and top shared axes to zero-ablate (default: 3).",
    )
    p_contrast.add_argument("--prepend-bos", action="store_true", help="Prepend BOS (or EOS fallback) prefix.")
    p_contrast.add_argument("--prepend-newline", action="store_true", help="Prepend newline prefix.")
    p_contrast.add_argument("--contrast-out", type=str, default=None, help="Output JSON path for contrastive diff.")

    p_gablate = subparsers.add_parser(
        "group-ablate",
        aliases=["group_ablate"],
        help="Simultaneously zero-clamp axis clusters at target layer (matched & cross-ablation check).",
    )
    _add_shared_args(p_gablate)
    p_gablate.add_argument("--prompt-a", type=str, default=None, help="Prompt A (default: sky answer_completion).")
    p_gablate.add_argument("--prompt-b", type=str, default=None, help="Prompt B (default: grass answer_completion).")
    p_gablate.add_argument("--cluster-a", type=str, default=None, help="Comma-separated axis IDs for cluster A (Sky).")
    p_gablate.add_argument("--cluster-b", type=str, default=None, help="Comma-separated axis IDs for cluster B (Grass).")
    p_gablate.add_argument("--positions", type=str, default="4,5,8,10", help="Comma-separated token positions to clamp.")
    p_gablate.add_argument("--model", type=str, default=None, help="Base model ID/path.")
    p_gablate.add_argument("--layer", type=int, default=None, help="Target middle layer.")
    p_gablate.add_argument("--device", type=str, default=None, help="Device: auto, cuda, mps, cpu.")
    p_gablate.add_argument("--dtype", type=str, default=None, help="Model dtype.")
    p_gablate.add_argument("--prepend-bos", action="store_true", help="Prepend BOS (or EOS fallback) prefix.")
    p_gablate.add_argument("--no-prepend-newline", action="store_true", help="Disable default newline prefix.")
    p_gablate.add_argument("--ablation-out", type=str, default=None, help="Output JSON path (default: <out-dir>/group_ablation_sky_vs_grass.json).")

    p_run = subparsers.add_parser("run", help="Run all 5 pipeline stages end-to-end (resumable).")
    _add_shared_args(p_run)
    _add_collect_args(p_run)
    _add_extract_args(p_run)
    _add_llm_args(p_run)
    _add_verify_report_args(p_run)

    return parser


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence overly chatty HTTP client logs unless verbose.
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


def _config_from_args(args: argparse.Namespace) -> ScoutConfig:
    raw_vars = vars(args).copy()
    config_path = raw_vars.pop("config", None)
    raw_vars.pop("command", None)
    raw_vars.pop("verbose", None)
    return load_config(config_path=config_path, overrides=raw_vars)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(bool(getattr(args, "verbose", False)))

    try:
        cfg = _config_from_args(args)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    cmd = args.command
    if cmd == "collect":
        from axis_scout.collect import run_collect

        run_collect(cfg)
    elif cmd == "extract":
        from axis_scout.extract import run_extract

        run_extract(cfg)
    elif cmd == "label":
        from axis_scout.label import run_label

        run_label(cfg)
    elif cmd == "verify":
        from axis_scout.verify import run_verify

        run_verify(cfg)
    elif cmd == "report":
        from axis_scout.report import run_report

        run_report(cfg)
    elif cmd in ("functional-label", "functional_label"):
        from axis_scout.functional_label import run_functional_label

        axis_ids = [s.strip() for s in args.axis_ids.split(",") if s.strip()] if args.axis_ids else None
        run_functional_label(
            cfg=cfg,
            source=args.source,
            axis_ids=axis_ids,
            use_logit_lens=not args.skip_logit_lens,
            logit_lens_topk=args.logit_lens_topk,
        )
    elif cmd in ("trace-prompt", "trace_prompt"):
        from axis_scout.trace_prompt import trace_prompt

        extra_layers = (
            [int(s.strip()) for s in args.extra_layers.split(",") if s.strip()]
            if args.extra_layers
            else None
        )
        res = trace_prompt(
            cfg=cfg,
            prompt=args.prompt,
            top_k=args.top_k,
            ablate_top_k=args.ablate_top_k,
            extra_layers=extra_layers,
            include_extra_checkpoints=not args.no_extra_layers,
            prepend_bos=args.prepend_bos,
            prepend_newline=args.prepend_newline,
            trace_out=args.trace_out,
        )
        print(res["markdown"])
        print(f"Saved full JSON trace to: {res['trace_json_path']}")
    elif cmd in ("contrast-prompts", "contrast_prompts"):
        from axis_scout.contrast_prompts import contrast_prompts

        if bool(args.prompt_a) != bool(args.prompt_b):
            parser.error("Provide both --prompt-a and --prompt-b, or omit both to run default benchmark pairs.")
        pairs = [(args.pair_name, args.prompt_a, args.prompt_b)] if args.prompt_a else None
        res = contrast_prompts(
            cfg=cfg,
            pairs=pairs,
            top_k=args.top_k,
            ablate_top_n=args.ablate_top_n,
            prepend_bos=args.prepend_bos,
            prepend_newline=args.prepend_newline,
            contrast_out=args.contrast_out,
        )
        print(res["markdown"])
        print(f"Saved contrastive JSON to: {res['contrast_json_path']}")
    elif cmd in ("group-ablate", "group_ablate"):
        from axis_scout.group_ablation import (
            DEFAULT_GRASS_CLUSTER,
            DEFAULT_PROMPT_A,
            DEFAULT_PROMPT_B,
            DEFAULT_SKY_CLUSTER,
            run_group_ablation,
        )

        positions = [int(s.strip()) for s in args.positions.split(",") if s.strip()]
        cluster_a = (
            [s.strip() for s in args.cluster_a.split(",") if s.strip()]
            if args.cluster_a
            else DEFAULT_SKY_CLUSTER
        )
        cluster_b = (
            [s.strip() for s in args.cluster_b.split(",") if s.strip()]
            if args.cluster_b
            else DEFAULT_GRASS_CLUSTER
        )
        res = run_group_ablation(
            cfg=cfg,
            prompt_a=args.prompt_a or DEFAULT_PROMPT_A,
            prompt_b=args.prompt_b or DEFAULT_PROMPT_B,
            sky_cluster=cluster_a,
            grass_cluster=cluster_b,
            positions=positions,
            prepend_newline=(not args.no_prepend_newline and not args.prepend_bos),
            prepend_bos=args.prepend_bos,
            out_json_path=args.ablation_out,
        )
        print(res["markdown"])
        print(f"Saved group ablation JSON to: {res['out_json_path']}")
    elif cmd == "run":
        from axis_scout.collect import run_collect
        from axis_scout.extract import run_extract
        from axis_scout.label import run_label
        from axis_scout.report import run_report
        from axis_scout.verify import run_verify

        run_collect(cfg)
        run_extract(cfg)
        run_label(cfg)
        run_verify(cfg)
        run_report(cfg)
    else:
        parser.error(f"Unknown command: {cmd}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
