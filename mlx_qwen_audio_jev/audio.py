"""Pure Apple Silicon MLX/NumPy audio decoding and Whisper log-mel frontend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import subprocess
import wave

import mlx.core as mx
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 128


@lru_cache(maxsize=8)
def load_mel_filters(filters_path: str, n_mels: int = N_MELS) -> mx.array:
    """Load precomputed mel filterbank matrix from mel_filters.npz as MLX float32."""
    with np.load(filters_path, allow_pickle=False) as data:
        key = f"mel_{n_mels}"
        if key not in data:
            raise ValueError(f"Key {key!r} not found in {filters_path}")
        return mx.array(data[key].astype(np.float32))


@lru_cache(maxsize=2)
def _periodic_hann_window(win_length: int = WIN_LENGTH) -> mx.array:
    """Exact match to torch.hann_window(win_length, periodic=True)."""
    n = np.arange(win_length, dtype=np.float64)
    w = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)
    return mx.array(w)


def _load_wav_fast(path: Path, duration: float = -1.0) -> np.ndarray | None:
    """Fast zero-subprocess decode for 16 kHz mono WAV/FLAC via soundfile/wave."""
    try:
        info = sf.info(str(path))
    except Exception:
        return None
    if info.samplerate != SAMPLE_RATE or info.channels != 1:
        return None
    max_frames = int(duration * SAMPLE_RATE) if duration >= 0 else -1
    samples, sr = sf.read(str(path), frames=max_frames, dtype="float32", always_2d=False)
    if sr != SAMPLE_RATE or samples.ndim != 1:
        return None
    return np.ascontiguousarray(samples, dtype=np.float32)


def _load_pcm_wave_fallback(path: Path, duration: float = -1.0) -> np.ndarray | None:
    """Pure-stdlib PCM16 WAV fallback if soundfile rejects metadata."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
                return None
            n_frames = w.getnframes()
            if duration >= 0:
                n_frames = min(n_frames, int(duration * SAMPLE_RATE))
            raw = w.readframes(n_frames)
    except (wave.Error, EOFError, OSError):
        return None
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def load_audio(path: str | Path, *, duration: float = -1.0) -> np.ndarray:
    """Decode audio file to 1D mono 16 kHz float32 NumPy waveform."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    samples = _load_wav_fast(p, duration=duration)
    if samples is None:
        samples = _load_pcm_wave_fallback(p, duration=duration)
    if samples is not None:
        if samples.size == 0:
            raise ValueError(f"Decoded empty audio from {p}")
        return samples

    cmd = ["ffmpeg", "-nostdin", "-threads", "1", "-i", str(p), "-map", "0:a:0"]
    if duration >= 0:
        cmd += ["-t", str(duration + 1)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Audio decoding failed for {p}; ensure ffmpeg is installed") from exc
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if duration >= 0:
        samples = samples[: int(duration * SAMPLE_RATE)]
    if samples.size == 0:
        raise ValueError(f"FFmpeg did not decode any audio samples from {p}")
    return samples


def _reflect_pad_1d(x: mx.array, pad: int) -> mx.array:
    """Reflect-pad last axis of 2D tensor [B, T] matching torch.stft(..., center=True)."""
    T = x.shape[1]
    if T > pad:
        left = x[:, 1 : pad + 1][:, ::-1]
        right = x[:, T - pad - 1 : T - 1][:, ::-1]
        return mx.concatenate([left, x, right], axis=1)
    # Short-clip fallback via NumPy reflect/edge
    arr = np.asarray(x)
    mode = "reflect" if T > 1 else "edge"
    padded = np.pad(arr, ((0, 0), (pad, pad)), mode=mode)
    return mx.array(padded)


class WhisperFrontend:
    """Pure MLX Whisper 128-bin log-mel spectrogram matching FunASR WhisperFrontend."""

    def __init__(self, filters_path: str | Path, n_mels: int = N_MELS):
        self.n_fft = N_FFT
        self.win_length = WIN_LENGTH
        self.hop_length = HOP_LENGTH
        self.n_mels = n_mels
        self.filters_path = str(Path(filters_path).expanduser().resolve())
        self.filters = load_mel_filters(self.filters_path, n_mels)  # [128, 201]
        self.window = _periodic_hann_window(self.win_length)  # [400]

    def log_mel_spectrogram(
        self, audio: mx.array | np.ndarray, ilens: mx.array | None = None
    ) -> tuple[mx.array, mx.array | None]:
        """Compute log-mel features `[B, 128, frames]` and output lengths."""
        if not isinstance(audio, mx.array):
            audio = mx.array(np.asarray(audio, dtype=np.float32))
        else:
            audio = audio.astype(mx.float32)
        if audio.ndim == 1:
            audio = audio[None, :]

        B = audio.shape[0]
        pad = self.n_fft // 2
        padded = _reflect_pad_1d(audio, pad)
        total_len = padded.shape[1]
        num_frames = 1 + (total_len - self.n_fft) // self.hop_length
        if num_frames <= 1:
            raise ValueError("Audio clip is too short to produce mel frames")

        # Drop the final STFT frame upfront (whisper deletes stft[..., :-1])
        used_frames = num_frames - 1
        # Extract strided frames cleanly via index gather [used_frames, n_fft]
        starts = mx.arange(used_frames)[:, None] * self.hop_length
        offsets = mx.arange(self.n_fft)[None, :]
        idx = starts + offsets  # [used_frames, 400]
        frames = padded[:, idx]  # [B, used_frames, 400]

        windowed = frames * self.window[None, None, :]
        stft = mx.fft.rfft(windowed, axis=-1)  # [B, used_frames, 201] complex64
        magnitudes = stft.real * stft.real + stft.imag * stft.imag  # [B, used_frames, 201]
        # Transpose magnitudes to [B, 201, used_frames] for filters @ magnitudes
        mel_spec = self.filters @ magnitudes.transpose(0, 2, 1)  # [B, 128, used_frames]

        log_spec = mx.log10(mx.maximum(mel_spec, 1e-10))
        max_per_item = mx.max(log_spec.reshape(B, -1), axis=-1)[:, None, None]
        log_spec = mx.maximum(log_spec, max_per_item - 8.0)
        log_spec = (log_spec + 4.0) / 4.0

        olens = ilens // self.hop_length if ilens is not None else None
        return log_spec, olens

    def __call__(
        self, audio: mx.array | np.ndarray, input_lengths: list[int] | np.ndarray | mx.array
    ) -> tuple[mx.array, mx.array]:
        if not isinstance(audio, mx.array):
            audio = mx.array(np.asarray(audio, dtype=np.float32))
        else:
            audio = audio.astype(mx.float32)
        if audio.ndim == 1:
            audio = audio[None, :]

        if isinstance(input_lengths, mx.array):
            lengths_list = [int(x) for x in input_lengths.tolist()]
        else:
            lengths_list = [int(x) for x in input_lengths]

        batch_size = audio.shape[0]
        if batch_size == 1:
            feat, feat_len = self.log_mel_spectrogram(
                audio[:, : lengths_list[0]], mx.array([lengths_list[0]], dtype=mx.int32)
            )
            return feat, feat_len

        feats = []
        feat_lens = []
        max_t = 0
        for i in range(batch_size):
            l_i = lengths_list[i]
            feat, feat_len = self.log_mel_spectrogram(
                audio[i : i + 1, :l_i], mx.array([l_i], dtype=mx.int32)
            )
            f0 = feat[0]  # [128, T_i]
            feats.append(f0)
            feat_lens.append(int(feat_len[0].item()))
            if f0.shape[1] > max_t:
                max_t = f0.shape[1]

        padded = []
        for f0 in feats:
            if f0.shape[1] < max_t:
                f0 = mx.pad(f0, [(0, 0), (0, max_t - f0.shape[1])])
            padded.append(f0)
        return mx.stack(padded, axis=0), mx.array(feat_lens, dtype=mx.int32)
