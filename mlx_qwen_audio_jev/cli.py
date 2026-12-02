"""Command-line interface for mlx-qwen-audio-jev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .model import JevModel
from .protocol import normalize_request, validation_report


def _parse_json_or_list(raw: str | None) -> Any:
    if raw is None:
        return None
    text = raw.strip()
    if text.startswith(("{", "[")):
        return json.loads(text)
    # Comma-separated shorthand for --choices "Rain,Traffic,Music"
    return [part.strip() for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-qwen-audio-jev",
        description="Pure Apple Silicon MLX inference for Qwen-Audio-3.1-Jev and Jev-Tiny.",
    )
    parser.add_argument(
        "--model",
        "--checkpoint",
        dest="model",
        default="qwen-audio-3.1-jev-tiny",
        help="Local checkpoint path, converted MLX dir, or HF repo ID/variant alias.",
    )
    parser.add_argument("--input", type=Path, help="Path to a Jev JSON request file.")
    parser.add_argument("--output", type=Path, help="Optional output JSON file path.")
    parser.add_argument("--audio", nargs="+", help="One or two local audio paths.")
    parser.add_argument(
        "--audio-roles",
        nargs="+",
        choices=("input", "reference", "comparison"),
        help="Optional roles matching --audio.",
    )
    parser.add_argument(
        "--mode",
        "--task",
        dest="mode",
        choices=("choice", "noul", "score"),
        help="Decision task mode: choice, noul, or score.",
    )
    parser.add_argument("--question", help="Decision question / instructions.")
    parser.add_argument(
        "--choices",
        "--criteria",
        dest="choices",
        help="JSON array/object or comma-separated choices / criteria.",
    )
    parser.add_argument("--score-values", help="JSON array of numeric values for score mapping.")
    parser.add_argument("--question-id", default="q1", help="Question ID (default: q1).")
    parser.add_argument(
        "--stream",
        "--streaming",
        dest="stream",
        action="store_true",
        help="Enable 160 ms streaming decisions (Jev-Tiny only).",
    )
    parser.add_argument(
        "--pad-final-chunk",
        action="store_true",
        help="Zero-pad partial final 160 ms chunk in streaming mode.",
    )
    parser.add_argument(
        "--quant",
        type=int,
        choices=(4, 8),
        default=None,
        help="Optional in-memory affine quantization bits (4 or 8) when loading unquantized BF16 weights.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default=None,
        help="Optional weight cast dtype for unquantized models.",
    )
    parser.add_argument("--max-length", type=int, default=2048, help="Max sequence length.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Disallow Hugging Face network lookups.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate request schema and local audio paths without loading the model.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit compact machine-readable JSON output (always JSON; compact if --json is set).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.input is not None:
        req_path = args.input.expanduser().resolve()
        request = json.loads(req_path.read_text(encoding="utf-8"))
        base_dir = req_path.parent
    else:
        if not args.audio or not args.mode or not args.question:
            parser.error("Provide --input <file.json> OR --audio, --mode, and --question")
        request = {
            "task": args.mode,
            "question": args.question,
            "audio": args.audio if len(args.audio) > 1 else args.audio[0],
            "question_id": args.question_id,
        }
        if args.choices is not None:
            request["criteria"] = _parse_json_or_list(args.choices)
        if args.audio_roles is not None:
            request["audio_roles"] = args.audio_roles
        if args.score_values is not None:
            request["score_values"] = json.loads(args.score_values)
        if args.stream:
            request["streaming"] = True
        if args.pad_final_chunk:
            request["pad_final_chunk"] = True
        base_dir = Path.cwd()

    normalized = normalize_request(request, base_dir=base_dir)
    if args.validate_only:
        payload = validation_report(normalized)
    else:
        runner = JevModel(
            args.model,
            max_length=args.max_length,
            dtype=args.dtype,
            quantize_bits=args.quant,
            local_files_only=args.local_files_only,
        )
        payload = runner.infer(normalized)

    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=None if args.json else 2,
        separators=(",", ":") if args.json else None,
        allow_nan=False,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
