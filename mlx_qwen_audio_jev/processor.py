"""Pure MLX processor and streaming input packer for Qwen-Audio-3.1-Jev."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import mlx.core as mx
import numpy as np

from .audio import HOP_LENGTH, N_MELS, SAMPLE_RATE, WhisperFrontend, load_audio
from .protocol import STREAMING_DECISION_TOKEN, bundle_for, normalize_request
from .tokenizer import JevTokenizer

AUDIO_MARKER = re.compile(r"<\|FUNAUDIO:([^|]+)\|>")
CHUNK_SAMPLES = 2560  # 160 ms at 16 kHz


class JevProcessor:
    def __init__(
        self,
        tokenizer: JevTokenizer,
        mel_filters_path: str | Path,
        max_length: int = 2048,
        *,
        audio_downsample: int = 8,
        window_size: int = 6000,
    ):
        self.tokenizer = tokenizer
        self.decision_token_id = tokenizer.decision_token_id()
        self.mel_filters_path = Path(mel_filters_path).expanduser().resolve()
        if not self.mel_filters_path.is_file():
            raise ValueError("Jev checkpoint is missing mel_filters.npz")
        self.max_length = max_length
        self.audio_downsample = audio_downsample
        self.window_size = window_size
        self.frontend = WhisperFrontend(self.mel_filters_path)

    @classmethod
    def from_pretrained(cls, path: str | Path, *, max_length: int = 2048) -> "JevProcessor":
        root = Path(path).expanduser().resolve()
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        audio = config.get("audio_config") or {}
        tiny = config.get("variant") in ("tiny", "qwen-audio-3.1-jev-tiny")
        downsample = 4 * audio.get("adaptor_downsample_rate", 4 if tiny else 2)
        tokenizer = JevTokenizer(root)
        return cls(
            tokenizer,
            root / "mel_filters.npz",
            max_length=max_length,
            audio_downsample=downsample,
            window_size=audio.get("window_size", 6000),
        )

    def _audio_token_count(self, frames: int) -> int:
        rate = self.audio_downsample
        windows, tail = divmod(frames, self.window_size)
        return windows * ((self.window_size + rate - 1) // rate) + (tail + rate - 1) // rate

    def __call__(self, request: dict | str | Path, *, base_dir: str | Path | None = None) -> dict:
        if isinstance(request, (str, Path)):
            path = Path(request).expanduser().resolve()
            request = json.loads(path.read_text(encoding="utf-8"))
            if base_dir is None:
                base_dir = path.parent
        normalized = normalize_request(request, base_dir)
        if normalized.get("streaming"):
            raise ValueError("Use JevStreamingSession or streaming_inputs for a streaming request")
        system, user, _ = bundle_for(normalized)["example"]["messages"]

        parts = AUDIO_MARKER.split(user["content"])
        references = user["audios"]

        def decode(key: str) -> np.ndarray:
            audio = references[key]
            return load_audio(audio["path"], duration=audio["duration"])

        audio_keys = list(dict.fromkeys(key for marker in parts[1::2] for key in marker.split(",")))
        if len(audio_keys) <= 1:
            waveforms = {k: decode(k) for k in audio_keys}
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                waveforms = dict(zip(audio_keys, pool.map(decode, audio_keys), strict=True))

        encode = self.tokenizer.encode
        input_ids = encode(f"<|im_start|>system\n{system['content']}<|im_end|>\n")
        input_ids.extend(encode("<|im_start|>user\n"))
        speech: list[mx.array] = []
        starts: list[int] = []
        counts: list[int] = []

        for index, part in enumerate(parts):
            if index % 2 == 0:
                if part:
                    input_ids.extend(encode(part))
                continue
            signals = [waveforms[key] for key in part.split(",")]
            waveform = signals[0] if len(signals) == 1 else np.concatenate(signals, axis=0)
            features, lengths = self.frontend(waveform[None, :], [waveform.size])
            feat0 = features[0]  # [128, frames]
            if feat0.ndim != 2 or feat0.shape[0] != N_MELS:
                raise ValueError("The Whisper frontend must return [128 mel bins, frames]")
            frames = int(lengths[0].item())
            count = self._audio_token_count(frames)
            starts.append(len(input_ids))
            counts.append(count)
            input_ids.extend([0] * count)
            # [frames, 128]
            speech.append(feat0.transpose(1, 0))

        if (
            len(input_ids) > self.max_length
            or input_ids[-1] != self.decision_token_id
            or input_ids.count(self.decision_token_id) != 1
        ):
            raise ValueError("Audio packing failed; check audio and sequence length")

        return {
            "input_ids": mx.array([input_ids], dtype=mx.int32),
            "speech": speech,
            "feature_beg": starts,
            "fake_token_len": counts,
            "decision_position": len(input_ids) - 1,
        }


def stream_prefix(processor: JevProcessor, request: dict | None = None, *, data: dict | None = None) -> tuple[list[int], int]:
    if processor.audio_downsample != 16:
        raise ValueError("Streaming supports the Qwen-Audio-3.1-Jev-Tiny 16-mel-frames-per-token configuration")
    data = bundle_for(request) if data is None else data
    system = data["example"]["messages"][0]["content"]
    text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    marker = processor.tokenizer.decision_token_id(STREAMING_DECISION_TOKEN)
    return processor.tokenizer.encode(text, add_special_tokens=False), marker


def chunk_features(processor: JevProcessor, waveform: np.ndarray | mx.array) -> list[mx.array]:
    frontend = processor.frontend
    if (frontend.hop_length, frontend.n_mels) != (HOP_LENGTH, N_MELS):
        raise ValueError("Streaming requires the 16 kHz / 128 mel frontend")
    arr = np.asarray(waveform, dtype=np.float32) if not isinstance(waveform, np.ndarray) else waveform.astype(np.float32, copy=False)
    if arr.ndim != 1 or arr.size == 0 or arr.size % CHUNK_SAMPLES != 0:
        raise ValueError("Streaming audio must contain complete 2560-sample chunks")
    if not np.isfinite(arr).all():
        raise ValueError("Streaming audio contains non-finite samples")
    chunks = arr.reshape(-1, CHUNK_SAMPLES)
    n_chunks = chunks.shape[0]
    features, lengths = frontend.log_mel_spectrogram(
        mx.array(chunks), mx.full((n_chunks,), CHUNK_SAMPLES, dtype=mx.int32)
    )
    if features.shape != (n_chunks, N_MELS, 16) or not bool(mx.all(lengths == 16).item()):
        raise ValueError("Each streaming chunk must produce 16 mel frames")
    # Transpose to [n_chunks, 16, 128] and unbind into list of [16, 128]
    feat_t = features.transpose(0, 2, 1)
    return [feat_t[i] for i in range(n_chunks)]


def packed_stream(
    prefix: list[int],
    marker: int,
    speech: list[mx.array],
    max_length: int,
    *,
    all_positions: bool = True,
) -> dict:
    count = len(speech)
    if count == 0 or len(prefix) + 2 * count > max_length:
        raise ValueError("Streaming context exceeds sequence length or has no complete chunks")
    ids = list(prefix)
    starts = []
    for _ in speech:
        starts.append(len(ids))
        ids.extend((0, marker))
    result = {
        "input_ids": mx.array([ids], dtype=mx.int32),
        "speech": speech,
        "feature_beg": starts,
        "fake_token_len": [1] * count,
    }
    if all_positions:
        result["decision_positions"] = [p + 1 for p in starts]
    else:
        result["decision_position"] = len(ids) - 1
    return result


def streaming_inputs(
    processor: JevProcessor,
    request: dict | str | Path,
    *,
    base_dir: str | Path | None = None,
    pad_final_chunk: bool = False,
) -> tuple[dict, int]:
    if type(pad_final_chunk) is not bool:
        raise ValueError("pad_final_chunk must be a boolean")
    if isinstance(request, (str, Path)):
        p = Path(request).expanduser().resolve()
        request = json.loads(p.read_text(encoding="utf-8"))
        if base_dir is None:
            base_dir = p.parent
    normalized = normalize_request({**request, "streaming": True}, base_dir)
    prefix, marker = stream_prefix(processor, normalized)
    waveform = load_audio(normalized["audio"][0], duration=-1.0)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Expected nonempty finite mono streaming audio")
    samples = int(waveform.size)
    padding = (-samples) % CHUNK_SAMPLES
    if padding and not pad_final_chunk:
        raise ValueError("Streaming audio has a partial 160 ms chunk; enable pad_final_chunk explicitly")
    if len(prefix) + 2 * ((samples + padding) // CHUNK_SAMPLES) > processor.max_length:
        raise ValueError("Streaming context exceeds sequence length")
    if padding:
        waveform = np.pad(waveform, (0, padding), mode="constant")
    speech = chunk_features(processor, waveform)
    return packed_stream(prefix, marker, speech, processor.max_length), samples
