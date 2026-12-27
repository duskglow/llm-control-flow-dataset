"""Configuration schema and YAML/CLI merging for axis_scout."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ScoutConfig:
    """Full pipeline configuration for axis_scout."""

    # Model & collection (Stage 1)
    model: str = "Qwen/Qwen2.5-0.5B"
    layer: int | None = None
    device: str = "auto"
    dtype: str = "auto"
    corpus: str | None = None
    text_field: str = "text"
    max_chunks: int = 3000
    min_chunk_chars: int = 80
    max_chunk_chars: int = 1800
    max_seq_len: int = 512
    batch_size: int = 8
    tokens_per_doc: int = 16
    token_strategy: str = "non_trivial"  # non_trivial | clause_final | all
    shard_size: int = 500
    save_parquet: bool = False

    # Extraction & filtering (Stage 2)
    method: str = "sae"  # sae | svd
    sae_expansion: int = 4
    sae_l1_coeff: float = 1e-3
    sae_topk: int | None = None
    sae_tied: bool = False
    sae_epochs: int = 10
    sae_batch_size: int = 1024
    sae_lr: float = 1e-3
    min_firing_rate: float = 0.001
    max_firing_rate: float = 0.40
    svd_components: int = 256

    # Structural-noise filter thresholds
    pos_corr_threshold: float = 0.60
    whitespace_dom_threshold: float = 0.50
    punct_dom_threshold: float = 0.50
    non_alnum_dom_threshold: float = 0.60
    token_identity_threshold: float = 0.50
    min_unique_tokens_top20: int = 4

    # Local OpenAI-compatible API (Stages 3 & 4)
    api_base: str = "http://localhost:8080/v1"
    api_model: str = "local-model"
    api_key: str = "EMPTY"
    api_timeout: float = 120.0
    api_max_retries: int = 3
    api_temperature: float = 0.0
    api_max_tokens: int = 2048
    api_disable_thinking: bool = False
    api_reasoning_effort: str | None = None
    api_json_mode: bool = False

    # Dry-run, verification & triage (Stages 3, 4, 5)
    max_axes: int | None = None
    verify_threshold: float = 0.75
    min_coherence_score: float = 2.0
    min_kurtosis: float = 3.0
    min_unique_docs_top30: int = 5
    quiz_high_count: int = 6
    quiz_low_count: int = 6

    # General
    out_dir: str = "./out"
    seed: int = 42
    force: bool = False

    def validate(self) -> None:
        if self.method not in ("sae", "svd"):
            raise ValueError(f"Unsupported method '{self.method}'. Expected 'sae' or 'svd'.")
        if self.token_strategy not in ("non_trivial", "clause_final", "all"):
            raise ValueError(
                f"Unsupported token_strategy '{self.token_strategy}'. "
                "Expected 'non_trivial', 'clause_final', or 'all'."
            )
        if self.sae_expansion < 1:
            raise ValueError("sae_expansion must be >= 1.")
        if self.sae_topk is not None and self.sae_topk < 1:
            raise ValueError("sae_topk must be >= 1 when set.")
        if not (0.0 <= self.min_firing_rate < self.max_firing_rate <= 1.0):
            raise ValueError("Require 0.0 <= min_firing_rate < max_firing_rate <= 1.0.")
        if self.svd_components < 1:
            raise ValueError("svd_components must be >= 1.")
        if self.max_axes is not None and self.max_axes < 1:
            raise ValueError("max_axes must be >= 1 when set.")
        if not (0.0 < self.verify_threshold <= 1.0):
            raise ValueError("verify_threshold must be in (0, 1].")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def out_path(self) -> Path:
        return Path(self.out_dir)

    @property
    def stage1_dir(self) -> Path:
        return self.out_path / "stage1_collect"

    @property
    def stage2_dir(self) -> Path:
        return self.out_path / "stage2_extract"

    @property
    def stage3_dir(self) -> Path:
        return self.out_path / "stage3_label"

    @property
    def stage4_dir(self) -> Path:
        return self.out_path / "stage4_verify"

    @property
    def cache_db_path(self) -> Path:
        return self.out_path / "api_cache.sqlite"

    @property
    def token_log_path(self) -> Path:
        return self.out_path / "token_usage.jsonl"


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ScoutConfig:
    """Load ScoutConfig from optional YAML file and apply explicit CLI overrides."""
    valid_fields = {f.name for f in fields(ScoutConfig)}
    merged: dict[str, Any] = {}

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file {path} must contain a YAML mapping.")
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        merged.update(raw)

    if overrides:
        for key, value in overrides.items():
            if key not in valid_fields:
                continue
            if value is not None:
                merged[key] = value

    cfg = ScoutConfig(**merged)
    cfg.validate()
    return cfg
