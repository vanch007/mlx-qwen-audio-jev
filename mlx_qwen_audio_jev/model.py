"""Pure MLX JevForAudioDecision model, JevModel high-level runner, and JevStreamingSession."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from .audio_encoder import JevAudioAdaptor, JevAudioEncoder, JevTinyAudioEncoder
from .backbone import Qwen3_5Backbone
from .config import JevConfig
from .processor import CHUNK_SAMPLES, JevProcessor, chunk_features, packed_stream, stream_prefix
from .protocol import (
    _prompt_bundle,
    bundle_for,
    normalize_request,
    response_for,
    score_values_for,
    stream_response_for,
    stream_step_for,
)
from .switch_layers import QuantizedSwitchLinear, SwitchLinear
from .variants import HF_REPOS, JEV, JEV_TINY, MLX_HF_REPOS, MLX_TINY_8BIT_REPO, normalize_variant

SAMPLE_RATE = 16000


class JevDecisionHeads(nn.Module):
    def __init__(self, config: JevConfig):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options, bias=True)
        self.noul = nn.Linear(config.hidden_size, 1, bias=True)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels, bias=True)


class _MoELanguageWrapper(nn.Module):
    """Matches checkpoint key prefix `language_model.model.*` for 34.8B MoE."""

    def __init__(self, model: Qwen3_5Backbone):
        super().__init__()
        self.model = model


@dataclass
class JevModelOutput:
    choice_logits: Optional[mx.array] = None
    noul_logits: Optional[mx.array] = None
    score_logits: Optional[mx.array] = None
    decision_state: Optional[mx.array] = None


class JevForAudioDecision(nn.Module):
    def __init__(self, config: JevConfig):
        super().__init__()
        self.config = config
        if config.variant == "tiny":
            self.language_model = Qwen3_5Backbone(config.text_config)
            self.audio_encoder = JevTinyAudioEncoder(config.audio_config)
        else:
            self.language_model = _MoELanguageWrapper(Qwen3_5Backbone(config.text_config))
            self.audio_encoder = JevAudioEncoder(config.audio_config)
        self.audio_adaptor = JevAudioAdaptor(config.audio_config, config.hidden_size)
        self.jev_decision_head = JevDecisionHeads(config)

    @property
    def _decoder(self) -> Qwen3_5Backbone:
        return (
            self.language_model
            if self.config.variant == "tiny"
            else self.language_model.model
        )

    def encode_audio(self, speech: list[mx.array]) -> list[mx.array]:
        cfg = self.config.audio_config
        if not speech or any(
            v.ndim != 2 or v.shape[1] != cfg.input_size or v.shape[0] == 0 for v in speech
        ):
            raise ValueError("Expected audio features [frames, mel bins]")
        chunks = [
            (i, start, v[start : start + cfg.window_size])
            for i, v in enumerate(speech)
            for start in range(0, v.shape[0], cfg.window_size)
        ]
        chunks.sort(key=lambda item: item[2].shape[0])
        bins, current = [], []
        for chunk in chunks:
            if current and (
                len(current) >= cfg.max_windows_per_batch
                or chunk[2].shape[0] > current[-1][2].shape[0] + cfg.bin_threshold
            ):
                bins.append(current)
                current = []
            current.append(chunk)
        bins.append(current)

        target_dtype = self.audio_encoder.conv1.conv.weight.dtype
        outputs: dict[tuple[int, int], mx.array] = {}
        for group in bins:
            max_len = max(item[2].shape[0] for item in group)
            padded = []
            for item in group:
                arr = item[2].astype(target_dtype)
                if arr.shape[0] < max_len:
                    arr = mx.pad(arr, [(0, max_len - arr.shape[0]), (0, 0)])
                padded.append(arr)
            features = mx.stack(padded, axis=0)
            lengths = mx.array([item[2].shape[0] for item in group], dtype=mx.int32)
            encoded, lengths = self.audio_encoder(features, lengths)
            adapted, lengths = self.audio_adaptor(encoded, lengths)
            mx.eval(adapted, lengths)
            for idx_in_group, (item, length) in enumerate(zip(group, lengths.tolist())):
                outputs[(item[0], item[1])] = adapted[idx_in_group, :length]

        result = []
        for index in range(len(speech)):
            parts = [outputs[key] for key in sorted(outputs) if key[0] == index]
            result.append(parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0))
        return result

    def _embed_and_inject(
        self,
        input_ids: mx.array,
        speech: list[mx.array],
        feature_beg: list[int],
        fake_token_len: list[int],
    ) -> mx.array:
        mask_token = input_ids == -60
        clamped = mx.maximum(input_ids, 0)
        embeds = self._decoder.embed_tokens(clamped)
        embeds = mx.where(mask_token[..., None], mx.array(0.0, dtype=embeds.dtype), embeds)

        acoustic = self.encode_audio(speech)
        if not len(acoustic) == len(feature_beg) == len(fake_token_len):
            raise ValueError("Audio spans do not match the attachments")

        seq_len = input_ids.shape[1]
        # Build spliced [1, seq_len, hidden] sequence cleanly without in-place item assignment
        spans = sorted(
            zip(feature_beg, fake_token_len, acoustic), key=lambda t: int(t[0])
        )
        segments = []
        cursor = 0
        for begin, count, value in spans:
            begin, count = int(begin), int(count)
            if value.shape[0] != count or begin < 0 or begin + count > seq_len:
                raise ValueError("Audio embedding length does not match the token placeholders")
            if begin > cursor:
                segments.append(embeds[:, cursor:begin, :])
            segments.append(value[None, :, :].astype(embeds.dtype))
            cursor = begin + count
        if cursor < seq_len:
            segments.append(embeds[:, cursor:seq_len, :])
        return segments[0] if len(segments) == 1 else mx.concatenate(segments, axis=1)

    def __call__(
        self,
        input_ids: mx.array,
        speech: list[mx.array],
        feature_beg: list[int],
        fake_token_len: list[int],
        decision_position: Optional[int] = None,
        decision_positions: Optional[list[int]] = None,
    ) -> JevModelOutput:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Jev accepts one inference question (batch=1)")
        if (decision_position is None) == (decision_positions is None):
            raise ValueError("Provide one decision_position or streaming decision_positions")
        positions = (
            [int(decision_position)]
            if decision_positions is None
            else [int(p) for p in decision_positions]
        )
        if not positions or any(not 0 <= p < input_ids.shape[1] for p in positions):
            raise ValueError("Decision position is outside the prefix")
        if decision_positions is not None and (
            self.config.variant != "tiny" or positions != sorted(set(positions))
        ):
            raise ValueError("Streaming requires Qwen-Audio-3.1-Jev-Tiny and strictly increasing decision positions")

        embeds = self._embed_and_inject(input_ids, speech, feature_beg, fake_token_len)
        hidden = self._decoder(inputs_embeds=embeds)
        if decision_positions is not None:
            state = hidden[:, mx.array(positions, dtype=mx.int32), :]
        else:
            state = hidden[:, positions[0], :]
        heads = self.jev_decision_head
        return JevModelOutput(
            choice_logits=heads.choice(state),
            noul_logits=heads.noul(state).squeeze(-1),
            score_logits=heads.score(state),
            decision_state=state,
        )


def should_quantize_path(path: str, input_dim: int, group_size: int = 64) -> bool:
    """Shared quantization predicate used by both convert.py and model loading."""
    if input_dim % group_size != 0:
        return False
    if not path.startswith("language_model."):
        return False
    if path.endswith(
        (
            "embed_tokens",
            "mlp.gate",
            "mlp.shared_expert_gate",
            "in_proj_a",
            "in_proj_b",
        )
    ):
        return False
    return True


def _apply_quantization_modules(model: JevForAudioDecision, quant_cfg: dict[str, Any]) -> None:
    """Replace quantized layers in `model` before loading quantized weights."""
    group_size = int(quant_cfg.get("group_size", 64))
    bits = int(quant_cfg.get("bits", 4))
    mode = str(quant_cfg.get("mode", "affine"))
    layer_overrides: dict[str, dict[str, Any]] = quant_cfg.get("layers") or {}

    def class_predicate(path: str, module: nn.Module):
        if path in layer_overrides:
            ov = layer_overrides[path]
            return False if ov is False else ov
        if isinstance(module, SwitchLinear):
            return (
                {"group_size": group_size, "bits": bits, "mode": mode}
                if should_quantize_path(path, module.weight.shape[-1], group_size)
                else False
            )
        if isinstance(module, nn.Linear):
            return (
                {"group_size": group_size, "bits": bits, "mode": mode}
                if should_quantize_path(path, module.weight.shape[-1], group_size)
                else False
            )
        return False

    nn.quantize(model, group_size=group_size, bits=bits, mode=mode, class_predicate=class_predicate)


def sanitize_weights(
    weights: dict[str, mx.array],
    config: JevConfig,
    *,
    already_mlx: bool = False,
) -> dict[str, mx.array]:
    """Convert raw HF PyTorch tensor layout to MLX layout."""
    out: dict[str, mx.array] = {}
    for key, val in weights.items():
        if "mtp." in key or "lm_head" in key:
            continue
        # Map AudioMLP Sequential indices (.mlp.0. / .mlp.2.) -> (.mlp.fc1. / .mlp.fc2.)
        if ".mlp.0." in key and key.startswith("audio_encoder."):
            key = key.replace(".mlp.0.", ".mlp.fc1.")
        elif ".mlp.2." in key and key.startswith("audio_encoder."):
            key = key.replace(".mlp.2.", ".mlp.fc2.")

        # Split fused MoE experts.gate_up_proj -> switch_mlp.gate_proj + switch_mlp.up_proj
        if ".mlp.experts.gate_up_proj" in key:
            prefix = key.split(".experts.gate_up_proj")[0]
            mid = val.shape[-2] // 2
            out[f"{prefix}.switch_mlp.gate_proj.weight"] = val[..., :mid, :]
            out[f"{prefix}.switch_mlp.up_proj.weight"] = val[..., mid:, :]
            continue
        if ".mlp.experts.down_proj" in key:
            prefix = key.split(".experts.down_proj")[0]
            out[f"{prefix}.switch_mlp.down_proj.weight"] = val
            continue

        # Transpose Conv1d weights from PyTorch [C_out, C_in, K] -> MLX [C_out, K, C_in]
        if not already_mlx and (
            key.endswith("conv1d.weight")
            or key.endswith("conv1.conv.weight")
            or key.endswith("conv2.conv.weight")
            or key.endswith("fsmn_block.weight")
        ):
            if val.ndim == 3:
                val = mx.moveaxis(val, 1, 2)

        out[key] = val

    return out


def _shard_files(root: Path) -> list[Path]:
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        names = sorted(set(wm.values()))
        return [root / n for n in names]
    single = root / "model.safetensors"
    if single.is_file():
        return [single]
    parts = sorted(root.glob("*.safetensors"))
    if not parts:
        raise FileNotFoundError(f"No .safetensors files found in {root}")
    return parts


def resolve_model_dir(
    model_or_path: str | Path,
    *,
    local_files_only: bool = False,
    quantize_bits: int | None = None,
) -> Path:
    p = Path(model_or_path).expanduser()
    if p.exists():
        return p.resolve()

    repo_root = Path(__file__).resolve().parents[1]
    converted_dir = repo_root / "converted"
    raw_str = str(model_or_path).strip()
    if "/" in raw_str:
        repo_id = raw_str
    else:
        canonical = None
        try:
            canonical = normalize_variant(raw_str)
        except ValueError:
            pass

        if canonical == JEV:
            local_34b = converted_dir / "Jev-34.8B-4bit"
            if (local_34b / "config.json").is_file():
                return local_34b.resolve()
        elif canonical == JEV_TINY:
            pref = "Jev-Tiny-8bit" if quantize_bits == 8 else "Jev-Tiny-bf16"
            local_tiny = converted_dir / pref
            if (local_tiny / "config.json").is_file():
                return local_tiny.resolve()

        if canonical == JEV_TINY and quantize_bits == 8:
            repo_id = MLX_TINY_8BIT_REPO
        elif canonical is not None:
            repo_id = MLX_HF_REPOS[canonical]
        else:
            repo_id = raw_str
    from huggingface_hub import snapshot_download

    if repo_id == HF_REPOS[JEV] and not local_files_only:
        # Guard against accidentally triggering a 65 GiB BF16 download on constrained disks
        import shutil
        free_gib = shutil.disk_usage(Path.home()).free / (1024**3)
        if free_gib < 75.0:
            raise RuntimeError(
                f"Refusing full 65 GiB snapshot_download of {repo_id} with only {free_gib:.1f} GiB free. "
                "Use converted/Jev-34.8B-4bit or stream_convert_hf_repo()."
            )

    path = snapshot_download(repo_id, local_files_only=local_files_only)
    return Path(path).resolve()


def load_model(
    model_or_path: str | Path,
    *,
    dtype: str | mx.Dtype | None = None,
    quantize_bits: int | None = None,
    local_files_only: bool = False,
) -> tuple[JevForAudioDecision, JevConfig, Path]:
    """Load a raw HF or converted MLX Jev checkpoint cleanly."""
    root = resolve_model_dir(
        model_or_path, local_files_only=local_files_only, quantize_bits=quantize_bits
    )
    config = JevConfig.from_pretrained(root)
    model = JevForAudioDecision(config)

    already_mlx = bool(config.mlx_format or config.quantization is not None)
    if config.quantization is not None:
        _apply_quantization_modules(model, config.quantization)

    target_dtype: Optional[mx.Dtype] = None
    if dtype is not None:
        if isinstance(dtype, str):
            target_dtype = getattr(mx, dtype)
        else:
            target_dtype = dtype

    shard_paths = _shard_files(root)
    loaded: dict[str, mx.array] = {}
    for shard in shard_paths:
        raw = mx.load(str(shard))
        sanitized = sanitize_weights(raw, config, already_mlx=already_mlx)
        if target_dtype is not None and config.quantization is None:
            for k, v in sanitized.items():
                if v.dtype in (mx.float32, mx.float16, mx.bfloat16) and not k.endswith("A_log"):
                    sanitized[k] = v.astype(target_dtype)
        loaded.update(sanitized)

    model.load_weights(list(loaded.items()), strict=True)
    del loaded

    if quantize_bits is not None and config.quantization is None:
        if quantize_bits not in (4, 8):
            raise ValueError("Supported in-memory quantization bits: 4 or 8")
        quant_cfg = {"group_size": 64, "bits": quantize_bits, "mode": "affine"}
        _apply_quantization_modules(model, quant_cfg)
        config.quantization = quant_cfg

    model.eval()
    mx.eval(model.parameters())
    return model, config, root


def probabilities_for(output: JevModelOutput, task: str, count: int, *, streaming: bool = False):
    if task == "noul":
        values = mx.sigmoid(output.noul_logits[0].astype(mx.float32))
        mx.eval(values)
        return values.tolist() if streaming else float(values.item())
    logits = output.choice_logits if task == "choice" else output.score_logits
    values = mx.softmax(logits[0, ..., :count].astype(mx.float32), axis=-1)
    mx.eval(values)
    return values.tolist()


class JevModel:
    """High-level pure MLX runner mirroring upstream qwen_audio_jev.JevModel."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        variant: str | None = None,
        max_length: int = 2048,
        dtype: str | mx.Dtype | None = None,
        quantize_bits: int | None = None,
        local_files_only: bool = False,
    ):
        self.model, self.config, self.checkpoint_dir = load_model(
            checkpoint,
            dtype=dtype,
            quantize_bits=quantize_bits,
            local_files_only=local_files_only,
        )
        if variant is not None and normalize_variant(variant) != self.config.canonical_variant:
            raise ValueError(
                f"Requested variant {variant!r}, but checkpoint is {self.config.canonical_variant!r}"
            )
        self.processor = JevProcessor.from_pretrained(self.checkpoint_dir, max_length=max_length)

    def infer(self, request: dict | str | Path, *, base_dir: str | Path | None = None) -> dict:
        if isinstance(request, (str, Path)):
            p = Path(request).expanduser().resolve()
            request = json.loads(p.read_text(encoding="utf-8"))
            if base_dir is None:
                base_dir = p.parent
        normalized = normalize_request(request, base_dir)
        if normalized.get("streaming") and self.config.variant != "tiny":
            raise ValueError("Streaming requires Qwen-Audio-3.1-Jev-Tiny")
        bundle = bundle_for(normalized)
        bundle["checkpoint"] = {"variant": self.config.canonical_variant}

        if normalized.get("streaming"):
            from .processor import streaming_inputs

            inputs, samples = streaming_inputs(
                self.processor,
                normalized,
                pad_final_chunk=bool(normalized.get("pad_final_chunk", False)),
            )
            output = self.model(**inputs)
            qid = bundle["question_id"]
            count = len(bundle["request"]["questions"][qid]["criteria"])
            probs = probabilities_for(output, normalized["task"], count, streaming=True)
            return stream_response_for(bundle, probs, samples)

        inputs = self.processor(normalized)
        output = self.model(**inputs)
        qid = bundle["question_id"]
        count = len(bundle["request"]["questions"][qid]["criteria"])
        probs = probabilities_for(output, normalized["task"], count, streaming=False)
        return response_for(bundle, probs)

    def predict(
        self,
        *,
        audio: str | list[str],
        question: str,
        task: str,
        criteria=None,
        question_id: str = "q1",
        audio_roles: list[str] | None = None,
        score_values: list[float] | None = None,
        streaming: bool = False,
        pad_final_chunk: bool = False,
    ) -> dict:
        request: dict[str, Any] = {
            "audio": audio,
            "question": question,
            "task": task,
            "question_id": question_id,
            "streaming": streaming,
            "pad_final_chunk": pad_final_chunk,
        }
        for k, v in (("criteria", criteria), ("audio_roles", audio_roles), ("score_values", score_values)):
            if v is not None:
                request[k] = v
        return self.infer(request)

    def streaming_session(
        self,
        *,
        task: str,
        question: str,
        criteria=None,
        question_id: str = "q1",
        score_values: list[float] | None = None,
        use_kv_cache: bool = True,
    ) -> "JevStreamingSession":
        return JevStreamingSession(
            self.model,
            self.processor,
            task=task,
            question=question,
            criteria=criteria,
            question_id=question_id,
            score_values=score_values,
            use_kv_cache=use_kv_cache,
        )


class JevStreamingSession:
    """Resident Tiny streaming session supporting incremental KV+SSM cache (default) or full recompute."""

    def __init__(
        self,
        model: JevForAudioDecision,
        processor: JevProcessor,
        *,
        task: str,
        question: str,
        criteria=None,
        question_id: str = "q1",
        score_values: list[float] | None = None,
        use_kv_cache: bool = True,
    ):
        if model.config.variant != "tiny":
            raise ValueError("Streaming requires Qwen-Audio-3.1-Jev-Tiny")
        if criteria is None and task == "noul":
            criteria = [0, 1]
        self.request = {"task": task, "question_id": question_id}
        self.bundle = _prompt_bundle(
            task,
            question,
            criteria,
            question_id,
            [{"id": "audio_0", "role": "input"}],
            {},
            [],
            streaming=True,
        )
        self.bundle["streaming"] = True
        if score_values is not None:
            self.bundle["score_values"] = score_values_for(task, criteria, score_values)
        self.bundle["checkpoint"] = {"variant": JEV_TINY}
        self.prefix, self.marker = stream_prefix(processor, data=self.bundle)
        self.model = model
        self.processor = processor
        self.use_kv_cache = use_kv_cache
        self.buffer = np.empty(0, dtype=np.float32)
        self.speech: list[mx.array] = []
        self.closed = False

        self._cache = None
        self._marker_embed = None
        if self.use_kv_cache:
            decoder = self.model._decoder
            self._cache = decoder.make_cache()
            prefix_ids = mx.array([self.prefix], dtype=mx.int32)
            _ = decoder(prefix_ids, cache=self._cache)
            self._marker_embed = decoder.embed_tokens(mx.array([[self.marker]], dtype=mx.int32))
            mx.eval(self._marker_embed)
            for c in self._cache:
                if hasattr(c, "keys") and c.keys is not None:
                    mx.eval(c.keys, c.values)
                elif hasattr(c, "conv_state") and c.conv_state is not None:
                    mx.eval(c.conv_state, c.ssm_state)

    def push(self, samples) -> list[dict]:
        if self.closed:
            raise ValueError("Streaming session is closed")
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            raise ValueError("push expects finite mono 16 kHz samples")
        pending = np.concatenate([self.buffer, arr]) if self.buffer.size else arr.copy()
        total = len(self.speech) + pending.size // CHUNK_SAMPLES
        if len(self.prefix) + 2 * total > self.processor.max_length:
            raise ValueError("Streaming context exceeds sequence length; start a new session")

        results: list[dict] = []
        speech = list(self.speech)
        q_meta = self.bundle["request"]["questions"][self.request["question_id"]]
        count = len(q_meta["criteria"])
        heads = self.model.jev_decision_head
        decoder = self.model._decoder

        while pending.size >= CHUNK_SAMPLES:
            chunk, pending = pending[:CHUNK_SAMPLES], pending[CHUNK_SAMPLES:]
            feats = chunk_features(self.processor, chunk)
            speech.extend(feats)

            if self.use_kv_cache:
                # Encode single 16-frame chunk [1, 16, 128] -> [1, 1, hidden]
                audio_emb = self.model.encode_audio(feats)[0][None, :, :].astype(self._marker_embed.dtype)
                step_embeds = mx.concatenate([audio_emb, self._marker_embed], axis=1)
                hidden = decoder(inputs_embeds=step_embeds, cache=self._cache)
                state = hidden[:, 1, :]
                out = JevModelOutput(
                    choice_logits=heads.choice(state),
                    noul_logits=heads.noul(state).squeeze(-1),
                    score_logits=heads.score(state),
                    decision_state=state,
                )
            else:
                inputs = packed_stream(
                    self.prefix, self.marker, speech, self.processor.max_length, all_positions=False
                )
                out = self.model(**inputs)

            probability = probabilities_for(out, self.request["task"], count, streaming=False)
            step = len(speech)
            results.append(stream_step_for(self.bundle, probability, step, step * CHUNK_SAMPLES))

        self.buffer = pending.copy()
        self.speech = speech
        return results

    def finish(self, *, pad_final_chunk: bool = False) -> list[dict]:
        if type(pad_final_chunk) is not bool:
            raise ValueError("pad_final_chunk must be a boolean")
        if self.closed:
            raise ValueError("Streaming session is closed")
        results: list[dict] = []
        if self.buffer.size:
            if not pad_final_chunk:
                raise ValueError("Partial 160 ms chunk remains; explicitly enable pad_final_chunk")
            valid_samples = len(self.speech) * CHUNK_SAMPLES + self.buffer.size
            padding = CHUNK_SAMPLES - self.buffer.size
            results = self.push(np.zeros(padding, dtype=np.float32))
            results[-1].update(
                end_sample=valid_samples,
                time_seconds=valid_samples / SAMPLE_RATE,
                padded_samples=padding,
            )
        self.closed = True
        return results
