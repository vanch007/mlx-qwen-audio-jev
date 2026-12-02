"""End-to-end inference and streaming parity tests for Qwen-Audio-3.1-Jev-Tiny."""

from __future__ import annotations

import json
from pathlib import Path
import wave

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen_audio_jev import JevModel
from mlx_qwen_audio_jev.audio import load_audio


def _tiny_ckpt() -> Path:
    converted = Path(__file__).resolve().parents[1] / "converted" / "Jev-Tiny-bf16"
    if converted.is_dir():
        return converted
    candidates = list(
        Path.home().glob(
            ".cache/huggingface/hub/models--FunAudioLLM--Qwen-Audio-3.1-Jev-Tiny/snapshots/*"
        )
    )
    assert candidates, "Jev-Tiny checkpoint not found locally"
    return candidates[0]


def _make_speech_like_wav(path: Path, seconds: float = 1.28, freq: float = 220.0) -> None:
    sr = 16000
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2 * np.pi * freq * t) + 0.12 * np.sin(2 * np.pi * (2 * freq) * t)
    pcm = np.round(sig * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


@pytest.fixture(scope="module")
def tiny_model() -> JevModel:
    return JevModel(_tiny_ckpt(), local_files_only=True)


def test_tiny_choice_noul_score_and_streaming(tiny_model: JevModel, tmp_path: Path) -> None:
    wav1 = tmp_path / "a1.wav"
    wav2 = tmp_path / "a2.wav"
    _make_speech_like_wav(wav1, seconds=1.0, freq=220.0)
    _make_speech_like_wav(wav2, seconds=1.0, freq=440.0)

    c = tiny_model.predict(
        audio=str(wav1),
        task="choice",
        question="Which sound is most prominent in audio_0?",
        criteria=["Music", "Human speech", "Rain", "Road traffic"],
    )["answers"]["q1"]
    assert c["type"] == "choice"
    assert sum(c["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    n = tiny_model.predict(
        audio=[str(wav1), str(wav2)],
        audio_roles=["reference", "comparison"],
        task="noul",
        question="Are audio_0 and audio_1 spoken by the same person?",
        criteria={"true": "Same speaker.", "false": "Different speakers."},
    )["answers"]["q1"]
    assert n["type"] == "noul"
    assert 0.0 <= n["noul"] <= 1.0

    s = tiny_model.predict(
        audio=str(wav1),
        task="score",
        question="Rate the overall speech quality of audio_0 from 1 to 5.",
        criteria=["Very poor", "Poor", "Fair", "Good", "Excellent"],
        score_values=[1, 2, 3, 4, 5],
    )["answers"]["q1"]
    assert s["type"] == "score"
    assert 1.0 <= s["mapped_score"] <= 5.0


def test_tiny_streaming_session_kv_cache_matches_full_fp32(tmp_path: Path) -> None:
    # Verify incremental KV+SSM cache matches full recompute in FP32 to < 1e-4
    hf_candidates = list(
        Path.home().glob(
            ".cache/huggingface/hub/models--FunAudioLLM--Qwen-Audio-3.1-Jev-Tiny/snapshots/*"
        )
    )
    if not hf_candidates:
        pytest.skip("Raw Tiny checkpoint not present for FP32 cache equivalence test")
    m32 = JevModel(hf_candidates[0], dtype="float32", local_files_only=True)
    wav = tmp_path / "stream.wav"
    _make_speech_like_wav(wav, seconds=0.80)
    samples = load_audio(wav)

    s_kv = m32.streaming_session(
        task="noul", question="Is human speech active now?", use_kv_cache=True
    )
    s_full = m32.streaming_session(
        task="noul", question="Is human speech active now?", use_kv_cache=False
    )
    r_kv = s_kv.push(samples[:2560]) + s_kv.push(samples[2560:6000]) + s_kv.finish(pad_final_chunk=True)
    r_full = s_full.push(samples[:2560]) + s_full.push(samples[2560:6000]) + s_full.finish(pad_final_chunk=True)
    assert len(r_kv) == len(r_full) == 3
    for a, b in zip(r_kv, r_full):
        assert a["end_sample"] == b["end_sample"]
        assert abs(a["response"]["answers"]["q1"]["noul"] - b["response"]["answers"]["q1"]["noul"]) < 1e-4
