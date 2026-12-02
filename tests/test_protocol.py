"""Protocol, config, and CLI validation tests."""

from __future__ import annotations

import json
from pathlib import Path
import wave

import numpy as np
import pytest

from mlx_qwen_audio_jev.cli import main as cli_main
from mlx_qwen_audio_jev.protocol import (
    answer_for,
    bundle_for,
    normalize_request,
    stream_response_for,
    validation_report,
)
from mlx_qwen_audio_jev.variants import JEV, JEV_TINY, normalize_variant


def _make_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(3200, dtype=np.int16).tobytes())


def test_variant_aliases() -> None:
    assert normalize_variant("base") == JEV
    assert normalize_variant("34.8b") == JEV
    assert normalize_variant("tiny") == JEV_TINY
    assert normalize_variant("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny") == JEV_TINY
    with pytest.raises(ValueError):
        normalize_variant("unknown-model")


def test_request_normalization_and_answers(tmp_path: Path) -> None:
    wav = tmp_path / "clip.wav"
    _make_wav(wav)

    req = normalize_request(
        {
            "task": "score",
            "question": "Rate quality",
            "criteria": ["Bad", "Okay", "Great"],
            "score_values": [1, 3, 5],
            "audio": "clip.wav",
        },
        base_dir=tmp_path,
    )
    bundle = bundle_for(req)
    assert bundle["question_id"] == "q1"
    ans = answer_for("score", req["criteria"], [0.1, 0.2, 0.7], score_values=[1, 3, 5])
    assert ans["mapped_score"] == pytest.approx(0.1 * 1 + 0.2 * 3 + 0.7 * 5)

    choice_ans = answer_for("choice", ["a", "b"], [0.25, 0.75])
    assert choice_ans["choice"] == "b"

    noul_ans = answer_for("noul", [0, 1], 0.85)
    assert noul_ans["noul"] == pytest.approx(0.85)

    sr = stream_response_for(
        {
            "question_id": "q1",
            "request": {"questions": {"q1": {"type": "noul", "criteria": [0, 1]}}},
        },
        [0.1, 0.9],
        3000,
    )
    assert sr["padded_samples"] == 2120
    assert len(sr["steps"]) == 2
    assert sr["steps"][-1]["time_seconds"] == pytest.approx(3000 / 16000)


def test_cli_validate_only(tmp_path: Path, capsys) -> None:
    wav = tmp_path / "sample.wav"
    _make_wav(wav)
    rc = cli_main(
        [
            "--audio",
            str(wav),
            "--mode",
            "choice",
            "--question",
            "What is this?",
            "--choices",
            "Speech,Music",
            "--validate-only",
            "--json",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["status"] == "VALIDATED"
    assert captured["task"] == "choice"
    assert list(captured["criteria"]) == ["Speech", "Music"]
