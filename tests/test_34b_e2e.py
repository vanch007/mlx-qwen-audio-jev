"""Architecture, quantization roundtrip, and end-to-end tests for Qwen-Audio-3.1-Jev (34.8B MoE)."""

from __future__ import annotations

from pathlib import Path
import wave

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_qwen_audio_jev import JevConfig, JevForAudioDecision, JevModel
from mlx_qwen_audio_jev.config import JevAudioConfig, JevTextConfig
from mlx_qwen_audio_jev.model import _apply_quantization_modules, should_quantize_path


def test_34b_synthetic_architecture_and_quantization_roundtrip() -> None:
    cfg = JevConfig(
        variant="base",
        hidden_size=128,
        text_config=JevTextConfig(
            model_type="qwen3_5_moe_text",
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            full_attention_interval=4,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        ),
        audio_config=JevAudioConfig(
            input_size=128,
            encoder_dim=64,
            attention_heads=4,
            num_blocks=2,
            kernel_size=5,
            adaptor_downsample_rate=2,
            adaptor_num_layers=1,
            adaptor_ffn_dim=64,
            adaptor_attention_heads=4,
        ),
    )
    model = JevForAudioDecision(cfg)
    _apply_quantization_modules(model, {"group_size": 64, "bits": 4, "mode": "affine"})
    assert isinstance(model.audio_encoder.blocks[0].attn.query, nn.Linear)
    assert isinstance(model.jev_decision_head.choice, nn.Linear)
    assert isinstance(model.language_model.model.layers[0].mlp.gate, nn.Linear)
    assert isinstance(model.language_model.model.layers[0].mlp.switch_mlp.gate_proj, nn.Module)
    assert should_quantize_path("language_model.model.layers.0.mlp.gate", 2048, 64) is False
    assert should_quantize_path("language_model.model.layers.0.mlp.shared_expert_gate", 2048, 64) is False
    assert should_quantize_path("language_model.model.layers.0.linear_attn.in_proj_a", 2048, 64) is False
    assert should_quantize_path("language_model.model.layers.0.linear_attn.in_proj_b", 2048, 64) is False
    assert should_quantize_path("language_model.model.embed_tokens", 2048, 64) is False
    assert should_quantize_path("audio_encoder.blocks.0.attn.query", 1280, 64) is False
    assert should_quantize_path("language_model.model.layers.0.mlp.switch_mlp.gate_proj", 2048, 64) is True

    # Verify forward pass through synthetic 4-bit quantized MoE + FSMN audio encoder
    speech = [mx.random.normal((20, 128)).astype(mx.bfloat16)]
    # Conv1(s=2)->10, Conv2(s=2)->5, Adaptor(k=2)->3 audio tokens
    ids = mx.array([[1, 2, 0, 0, 0, 3]], dtype=mx.int32)
    out = model(ids, speech, [2], [3], decision_position=5)
    mx.eval(out.choice_logits, out.noul_logits, out.score_logits)
    assert out.choice_logits.shape == (1, 64)
    assert out.noul_logits.shape == (1,)
    assert out.score_logits.shape == (1, 10)


def test_34b_converted_checkpoint_e2e(tmp_path: Path) -> None:
    ckpt = Path(__file__).resolve().parents[1] / "converted" / "Jev-34.8B-4bit"
    if not (ckpt / "model.safetensors.index.json").is_file():
        pytest.skip("Jev-34.8B-4bit converted checkpoint not present yet")

    wav = tmp_path / "tone.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    pcm = (0.3 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())

    m = JevModel(ckpt, local_files_only=True)
    c = m.predict(
        audio=str(wav),
        task="choice",
        question="Which sound is most prominent in audio_0?",
        criteria=["Music", "Human speech", "Rain", "Tone"],
    )["answers"]["q1"]
    assert c["type"] == "choice"
    assert sum(c["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    n = m.predict(
        audio=str(wav),
        task="noul",
        question="Does audio_0 contain human speech?",
    )["answers"]["q1"]
    assert n["type"] == "noul"
    assert 0.0 <= n["noul"] <= 1.0

    s = m.predict(
        audio=str(wav),
        task="score",
        question="Rate speech quality from 1 to 5.",
        criteria=["Very poor", "Poor", "Fair", "Good", "Excellent"],
        score_values=[1, 2, 3, 4, 5],
    )["answers"]["q1"]
    assert s["type"] == "score"
    assert 1.0 <= s["mapped_score"] <= 5.0
