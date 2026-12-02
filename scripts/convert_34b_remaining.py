"""Stream-convert 34.8B shards (1..22) safely one-by-one with disk-space guard."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from mlx_qwen_audio_jev.convert import stream_convert_hf_repo

_REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shard-by-shard 4-bit MLX converter for Qwen-Audio-3.1-Jev.")
    parser.add_argument("--repo-id", default="FunAudioLLM/Qwen-Audio-3.1-Jev")
    parser.add_argument("--meta-dir", type=Path, default=None, help="Optional local dir with upstream JSON/tokenizer metadata.")
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "converted" / "Jev-34.8B-4bit")
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--min-free-gib", type=float, default=15.0)
    args = parser.parse_args(argv)

    meta_dir = args.meta_dir
    if meta_dir is None:
        meta_dir = Path(
            snapshot_download(
                args.repo_id,
                allow_patterns=["*.json", "*.txt", "*.jinja", "*.npz", "LICENSE*", "*.md"],
            )
        )

    shard_order = [f"part-{i:05d}.safetensors" for i in range(1, 23)]
    stream_convert_hf_repo(
        args.repo_id,
        meta_dir,
        args.output_dir,
        bits=args.bits,
        group_size=args.group_size,
        dtype="bfloat16",
        min_free_gib=args.min_free_gib,
        shard_order=shard_order,
        verbose=True,
    )
    print("ALL 22 SHARDS CONVERTED SUCCESSFULLY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
