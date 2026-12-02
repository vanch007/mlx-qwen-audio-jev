"""CLI entrypoint tests covering --model, --audio, --mode, --choices, --question, --stream, --quant, --json."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import wave

import numpy as np


def _tiny_ckpt() -> Path:
    converted = Path(__file__).resolve().parents[1] / "converted" / "Jev-Tiny-bf16"
    if converted.is_dir():
        return converted
    candidates = list(
        Path.home().glob(
            ".cache/huggingface/hub/models--FunAudioLLM--Qwen-Audio-3.1-Jev-Tiny/snapshots/*"
        )
    )
    assert candidates, "Jev-Tiny checkpoint not found"
    return candidates[0]


def _write_wav(path: Path, seconds: float = 0.48) -> None:
    sr = 16000
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
    pcm = (0.2 * np.sin(2 * np.pi * 330.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_cli_choice_noul_score_stream_and_quant(tmp_path: Path) -> None:
    wav = tmp_path / "clip.wav"
    _write_wav(wav, seconds=0.48)
    ckpt = str(_tiny_ckpt())
    cli_bin = str(Path(__file__).resolve().parents[1] / ".venv" / "bin" / "mlx-qwen-audio-jev")

    res_choice = subprocess.run(
        [
            cli_bin,
            "--model",
            ckpt,
            "--audio",
            str(wav),
            "--mode",
            "choice",
            "--question",
            "What is in audio_0?",
            "--choices",
            "Tone,Speech,Rain",
            "--quant",
            "8",
            "--local-files-only",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_c = json.loads(res_choice.stdout)
    assert payload_c["answers"]["q1"]["type"] == "choice"

    res_stream = subprocess.run(
        [
            cli_bin,
            "--model",
            ckpt,
            "--audio",
            str(wav),
            "--mode",
            "noul",
            "--question",
            "Is human speech active now?",
            "--stream",
            "--pad-final-chunk",
            "--local-files-only",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_s = json.loads(res_stream.stdout)
    assert payload_s["streaming"] is True
    assert len(payload_s["steps"]) == 3
