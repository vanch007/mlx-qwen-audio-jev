"""Pure MLX audio decoding and Whisper log-mel frontend tests."""

from __future__ import annotations

from pathlib import Path
import wave

import mlx.core as mx
import numpy as np

from mlx_qwen_audio_jev.audio import WhisperFrontend, load_audio


def _mel_filters_path() -> Path:
    candidates = list(
        Path.home().glob(
            ".cache/huggingface/hub/models--FunAudioLLM--Qwen-Audio-3.1-Jev*/snapshots/*/mel_filters.npz"
        )
    )
    assert candidates, "Expected mel_filters.npz in HF cache"
    return candidates[0]


def test_load_audio_wav_fast_and_frontend(tmp_path: Path) -> None:
    wav = tmp_path / "tone.wav"
    sr = 16000
    t = np.linspace(0, 0.32, int(0.32 * sr), endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    pcm = np.round(sig * 32767.0).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())

    loaded = load_audio(wav)
    assert loaded.dtype == np.float32
    assert loaded.shape == (5120,)

    frontend = WhisperFrontend(_mel_filters_path())
    feats, lens = frontend(loaded[None, :], [loaded.size])
    mx.eval(feats, lens)
    assert feats.shape == (1, 128, 32)
    assert int(lens[0].item()) == 32
    assert bool(mx.all(mx.isfinite(feats)).item())
