"""Streaming shard-by-shard HF -> Apple Silicon MLX converter & quantizer."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import tempfile
from typing import Iterable

import mlx.core as mx

from .config import JevConfig
from .model import sanitize_weights, should_quantize_path

METADATA_FILES = (
    "LICENSE",
    "LICENSE_CODE.txt",
    "LICENSE_MEGATRON.txt",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "chat_template.jinja",
    "mel_filters.npz",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def _free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def _quantize_shard_tensors(
    tensors: dict[str, mx.array],
    *,
    bits: int | None,
    group_size: int = 64,
    mode: str = "affine",
) -> dict[str, mx.array]:
    if bits is None:
        return tensors
    out: dict[str, mx.array] = {}
    for key, val in tensors.items():
        if key.endswith(".weight") and val.ndim in (2, 3):
            mod_path = key[: -len(".weight")]
            if should_quantize_path(mod_path, val.shape[-1], group_size):
                w_q, scales, *biases = mx.quantize(
                    val, group_size=group_size, bits=bits, mode=mode
                )
                out[f"{mod_path}.weight"] = w_q
                out[f"{mod_path}.scales"] = scales
                if biases:
                    out[f"{mod_path}.biases"] = biases[0]
                continue
        out[key] = val
    return out


def convert_local_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    bits: int | None = None,
    group_size: int = 64,
    dtype: str = "bfloat16",
) -> Path:
    """Convert an already-downloaded local HF checkpoint (e.g. Jev-Tiny) to MLX."""
    src = Path(source_dir).expanduser().resolve()
    dst = Path(output_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg = JevConfig.from_dict(raw_cfg)
    target_dtype = getattr(mx, dtype)

    for fname in METADATA_FILES:
        fsrc = src / fname
        if fsrc.is_file():
            shutil.copy2(fsrc, dst / fname)

    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wm.values()))
    else:
        shard_names = ["model.safetensors"]

    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    for shard_name in shard_names:
        raw = mx.load(str(src / shard_name))
        sanitized = sanitize_weights(raw, cfg, already_mlx=False)
        for k, v in sanitized.items():
            if v.dtype in (mx.float32, mx.float16, mx.bfloat16) and not k.endswith("A_log"):
                sanitized[k] = v.astype(target_dtype)
        converted = _quantize_shard_tensors(
            sanitized, bits=bits, group_size=group_size, mode="affine"
        )
        mx.eval(*converted.values())
        out_shard = dst / shard_name
        mx.save_safetensors(str(out_shard), converted)
        for k, v in converted.items():
            new_weight_map[k] = shard_name
            total_bytes += v.nbytes
        del raw, sanitized, converted
        gc.collect()
        mx.clear_cache()

    out_cfg = dict(raw_cfg)
    out_cfg["mlx_format"] = True
    if bits is not None:
        out_cfg["quantization"] = {
            "group_size": group_size,
            "bits": bits,
            "mode": "affine",
        }
    else:
        out_cfg.pop("quantization", None)
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dst


def stream_convert_hf_repo(
    repo_id: str,
    meta_dir: str | Path,
    output_dir: str | Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    dtype: str = "bfloat16",
    min_free_gib: float = 15.0,
    shard_order: Iterable[str] | None = None,
    verbose: bool = True,
) -> Path:
    """Download ONE source shard at a time -> sanitize + quantize -> save MLX shard -> unlink source."""
    from huggingface_hub import hf_hub_download

    meta = Path(meta_dir).expanduser().resolve()
    dst = Path(output_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((meta / "config.json").read_text(encoding="utf-8"))
    cfg = JevConfig.from_dict(raw_cfg)
    target_dtype = getattr(mx, dtype)

    for fname in METADATA_FILES:
        fsrc = meta / fname
        if fsrc.is_file():
            shutil.copy2(fsrc, dst / fname)

    index_data = json.loads((meta / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = list(shard_order) if shard_order is not None else sorted(set(index_data["weight_map"].values()))

    progress_path = dst / ".convert_progress.json"
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        new_weight_map: dict[str, str] = progress.get("weight_map", {})
        completed: set[str] = set(progress.get("completed_shards", []))
        total_bytes: int = int(progress.get("total_bytes", 0))
    else:
        new_weight_map = {}
        completed = set()
        total_bytes = 0

    with tempfile.TemporaryDirectory(prefix="jev_shard_", dir=str(dst.parent)) as tmp_root:
        tmp_path = Path(tmp_root)
        for i, shard_name in enumerate(shard_names, 1):
            out_shard = dst / shard_name
            if shard_name in completed and out_shard.is_file():
                if verbose:
                    print(f"[{i}/{len(shard_names)}] Skipping already converted {shard_name}", flush=True)
                continue

            free = _free_gib(dst)
            if free < min_free_gib:
                raise RuntimeError(
                    f"Aborting before {shard_name}: only {free:.2f} GiB free (< {min_free_gib:.1f} GiB)"
                )

            if verbose:
                print(
                    f"[{i}/{len(shard_names)}] Downloading {shard_name} (free: {free:.2f} GiB)...",
                    flush=True,
                )
            local_shard: Path | None = None
            last_err: Exception | None = None
            for attempt in range(1, 6):
                try:
                    local_shard = Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            filename=shard_name,
                            local_dir=str(tmp_path),
                        )
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    hf_meta_cache = tmp_path / ".cache"
                    if hf_meta_cache.exists():
                        shutil.rmtree(hf_meta_cache, ignore_errors=True)
                    if attempt < 5:
                        import time
                        wait_s = min(30, 3 * attempt)
                        if verbose:
                            print(
                                f"    Download retry {attempt}/5 for {shard_name} after error ({exc}); sleeping {wait_s}s...",
                                flush=True,
                            )
                        time.sleep(wait_s)
            if local_shard is None:
                raise RuntimeError(f"Failed downloading {shard_name} after 5 attempts") from last_err
            try:
                raw = mx.load(str(local_shard))
                sanitized = sanitize_weights(raw, cfg, already_mlx=False)
                for k, v in sanitized.items():
                    if v.dtype in (mx.float32, mx.float16, mx.bfloat16) and not k.endswith("A_log"):
                        sanitized[k] = v.astype(target_dtype)
                converted = _quantize_shard_tensors(
                    sanitized, bits=bits, group_size=group_size, mode="affine"
                )
                mx.eval(*converted.values())
                mx.save_safetensors(str(out_shard), converted)
                for k, v in converted.items():
                    new_weight_map[k] = shard_name
                    total_bytes += v.nbytes
                del raw, sanitized, converted
            finally:
                # Unlink source shard immediately (plus any huggingface download metadata in tmp_path)
                if local_shard.exists():
                    local_shard.unlink()
                hf_meta_cache = tmp_path / ".cache"
                if hf_meta_cache.exists():
                    shutil.rmtree(hf_meta_cache, ignore_errors=True)
                gc.collect()
                mx.clear_cache()

            completed.add(shard_name)
            progress_path.write_text(
                json.dumps(
                    {
                        "completed_shards": sorted(completed),
                        "weight_map": new_weight_map,
                        "total_bytes": total_bytes,
                    }
                ),
                encoding="utf-8",
            )
            if verbose:
                print(
                    f"    Saved {shard_name} ({out_shard.stat().st_size / 1024**2:.1f} MiB); "
                    f"free after unlink: {_free_gib(dst):.2f} GiB",
                    flush=True,
                )

    out_cfg = dict(raw_cfg)
    out_cfg["mlx_format"] = True
    out_cfg["quantization"] = {
        "group_size": group_size,
        "bits": bits,
        "mode": "affine",
    }
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if progress_path.exists():
        progress_path.unlink()
    return dst
