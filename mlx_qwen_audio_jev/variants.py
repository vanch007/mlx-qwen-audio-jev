"""Public model identifiers and variant normalization for mlx-qwen-audio-jev."""

from __future__ import annotations

JEV = "qwen-audio-3.1-jev"
JEV_TINY = "qwen-audio-3.1-jev-tiny"
VARIANTS = (JEV, JEV_TINY)

HF_REPOS = {
    JEV: "FunAudioLLM/Qwen-Audio-3.1-Jev",
    JEV_TINY: "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
}

MLX_HF_REPOS = {
    JEV: "vanch007/Qwen-Audio-3.1-Jev-MLX-4bit",
    JEV_TINY: "vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-bf16",
}
MLX_TINY_8BIT_REPO = "vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-8bit"

_ALIASES = {
    JEV: JEV,
    JEV_TINY: JEV_TINY,
    "base": JEV,
    "jev": JEV,
    "34.8b": JEV,
    "35b": JEV,
    "tiny": JEV_TINY,
    "jev-tiny": JEV_TINY,
    "FunAudioLLM/Qwen-Audio-3.1-Jev": JEV,
    "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny": JEV_TINY,
}


def normalize_variant(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Unsupported Jev variant: {value!r}; choose {JEV!r} or {JEV_TINY!r}")
    key = value.strip()
    if key in _ALIASES:
        return _ALIASES[key]
    lower = key.lower()
    if lower in _ALIASES:
        return _ALIASES[lower]
    raise ValueError(f"Unsupported Jev variant: {value!r}; choose {JEV!r} or {JEV_TINY!r}")
