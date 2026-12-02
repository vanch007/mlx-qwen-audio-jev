"""Configuration classes for Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .variants import JEV, JEV_TINY, normalize_variant


@dataclass
class JevTextConfig:
    model_type: str = "qwen3_5_moe_text"
    vocab_size: int = 248576
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 32768
    attention_bias: bool = False
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    full_attention_interval: int = 4
    layer_types: list[str] = field(default_factory=list)
    rope_parameters: dict[str, Any] = field(
        default_factory=lambda: {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
        }
    )
    # MoE parameters (0 for dense Tiny)
    num_experts: int = 0
    num_experts_per_tok: int = 0
    decoder_sparse_step: int = 1
    shared_expert_intermediate_size: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True

    @property
    def rope_theta(self) -> float:
        return float((self.rope_parameters or {}).get("rope_theta", 10000000.0))

    @property
    def partial_rotary_factor(self) -> float:
        return float((self.rope_parameters or {}).get("partial_rotary_factor", 0.25))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JevTextConfig":
        valid_fields = cls.__dataclass_fields__
        kwargs = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**kwargs)
        if not cfg.layer_types:
            cfg.layer_types = [
                "linear_attention" if (i + 1) % cfg.full_attention_interval != 0 else "full_attention"
                for i in range(cfg.num_hidden_layers)
            ]
        return cfg


@dataclass
class JevAudioConfig:
    input_size: int = 128
    encoder_dim: int = 1280
    conv_dim: int = 1280
    attention_heads: int = 20
    kv_heads: int = 8
    head_dim: int = 128
    num_blocks: int = 32
    intermediate_size: int = 4608
    kernel_size: int = 31
    block_causal_size: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    adaptor_downsample_rate: int = 2
    adaptor_num_layers: int = 2
    adaptor_ffn_dim: int = 2048
    adaptor_attention_heads: int = 8
    window_size: int = 6000
    bin_threshold: int = 200
    max_windows_per_batch: int = 48

    @classmethod
    def from_dict(cls, data: dict[str, Any], variant: str = "base") -> "JevAudioConfig":
        defaults: dict[str, Any] = {}
        if variant == "tiny":
            defaults = {
                "encoder_dim": 1536,
                "conv_dim": 1280,
                "attention_heads": 16,
                "kv_heads": 8,
                "head_dim": 128,
                "num_blocks": 5,
                "intermediate_size": 4608,
                "block_causal_size": 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "adaptor_downsample_rate": 4,
                "adaptor_num_layers": 0,
            }
        merged = {**defaults, **data}
        valid_fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in merged.items() if k in valid_fields})


@dataclass
class JevConfig:
    model_type: str = "qwen_audio_jev"
    variant: str = "base"
    hidden_size: int = 2048
    max_choice_options: int = 64
    max_score_levels: int = 10
    text_config: JevTextConfig = field(default_factory=JevTextConfig)
    audio_config: JevAudioConfig = field(default_factory=JevAudioConfig)
    quantization: dict[str, Any] | None = None
    mlx_format: bool = False

    @property
    def canonical_variant(self) -> str:
        return JEV if self.variant == "base" else JEV_TINY

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JevConfig":
        raw_variant = data.get("variant", "base")
        canonical = normalize_variant(raw_variant)
        variant = "tiny" if canonical == JEV_TINY else "base"
        text_cfg = JevTextConfig.from_dict(data.get("text_config") or {})
        audio_cfg = JevAudioConfig.from_dict(data.get("audio_config") or {}, variant=variant)
        return cls(
            model_type=data.get("model_type", "qwen_audio_jev"),
            variant=variant,
            hidden_size=int(data.get("hidden_size", text_cfg.hidden_size)),
            max_choice_options=int(data.get("max_choice_options", 64)),
            max_score_levels=int(data.get("max_score_levels", 10)),
            text_config=text_cfg,
            audio_config=audio_cfg,
            quantization=data.get("quantization"),
            mlx_format=bool(data.get("mlx_format", False)),
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "JevConfig":
        cfg_path = Path(model_dir).expanduser().resolve() / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in {model_dir}")
        return cls.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
