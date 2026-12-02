"""Strict runtime isolation tests proving zero torch/torchaudio/transformers/scipy imports."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

FORBIDDEN_PREFIXES = ("torch", "torchaudio", "transformers", "scipy", "funasr", "cuda")


def _write_test_wav(path: Path, seconds: float = 0.64, sr: int = 16000) -> None:
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    pcm = (np.sin(2 * np.pi * 440.0 * t) * 16000).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_zero_forbidden_imports_on_package_and_cli_import() -> None:
    code = f"""
import sys
import mlx_qwen_audio_jev
from mlx_qwen_audio_jev import cli, convert, model, processor, audio, backbone
forbidden = [m for m in sys.modules if m.startswith({FORBIDDEN_PREFIXES!r})]
assert not forbidden, f"Forbidden runtime modules imported: {{forbidden}}"
print("CLEAN_IMPORT", len(sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CLEAN_IMPORT" in proc.stdout


def test_zero_forbidden_imports_during_tiny_inference_and_streaming(tmp_path: Path) -> None:
    # Locate Tiny checkpoint (converted or HF cache)
    converted_tiny = Path(__file__).resolve().parents[1] / "converted" / "Jev-Tiny-bf16"
    hf_cache_glob = list(
        Path.home().glob(
            ".cache/huggingface/hub/models--FunAudioLLM--Qwen-Audio-3.1-Jev-Tiny/snapshots/*"
        )
    )
    ckpt = converted_tiny if converted_tiny.is_dir() else (hf_cache_glob[0] if hf_cache_glob else None)
    assert ckpt is not None, "Expected Jev-Tiny checkpoint on disk for isolation inference test"

    wav_path = tmp_path / "sine.wav"
    _write_test_wav(wav_path, seconds=0.64)

    code = f"""
import sys
import numpy as np
from mlx_qwen_audio_jev import JevModel

m = JevModel({str(ckpt)!r}, local_files_only=True)
r_choice = m.predict(
    audio={str(wav_path)!r},
    task="choice",
    question="Which sound is in audio_0?",
    criteria=["Speech", "Tone", "Silence"],
)
assert r_choice["answers"]["q1"]["type"] == "choice"

r_noul = m.predict(
    audio={str(wav_path)!r},
    task="noul",
    question="Is human speech active?",
)
assert 0.0 <= r_noul["answers"]["q1"]["noul"] <= 1.0

r_score = m.predict(
    audio={str(wav_path)!r},
    task="score",
    question="Rate quality.",
    criteria=["Poor", "Fair", "Good"],
    score_values=[1, 3, 5],
)
assert "mapped_score" in r_score["answers"]["q1"]

sess = m.streaming_session(task="noul", question="Is human speech active now?")
steps = sess.push(np.zeros(2560, dtype=np.float32))
assert len(steps) == 1
steps2 = sess.finish(pad_final_chunk=True)
assert steps2 == []

forbidden = [m for m in sys.modules if m.startswith({FORBIDDEN_PREFIXES!r})]
assert not forbidden, f"Forbidden runtime modules imported during inference: {{forbidden}}"
print("CLEAN_INFER", len(sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CLEAN_INFER" in proc.stdout
