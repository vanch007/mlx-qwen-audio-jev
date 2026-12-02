"""Pure Rust-tokenizers wrapper for Qwen-Audio-Jev without transformers."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer

from .protocol import DECISION_TOKEN


class JevTokenizer:
    """Lightweight tokenizer backed directly by tokenizers.Tokenizer."""

    def __init__(self, model_dir: str | Path):
        root = Path(model_dir).expanduser().resolve()
        tok_json = root / "tokenizer.json"
        if not tok_json.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {root}")
        self._tokenizer = Tokenizer.from_file(str(tok_json))

        cfg_path = root / "tokenizer_config.json"
        self.config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

        # Synchronize added_tokens_decoder entries from tokenizer_config.json (e.g. Tiny missing <|audio_start|>/<|audio_end|> in tokenizer.json)
        vocab = self._tokenizer.get_vocab()
        decoder_map = self.config.get("added_tokens_decoder") or {}
        for tok_id_str, meta in sorted(decoder_map.items(), key=lambda kv: int(kv[0])):
            tok_id = int(tok_id_str)
            content = meta["content"]
            if content in vocab:
                continue
            expected_next = self._tokenizer.get_vocab_size()
            if tok_id != expected_next:
                raise ValueError(
                    f"Cannot align missing added token {content!r} at id {tok_id} (vocab size {expected_next})"
                )
            at = AddedToken(
                content,
                single_word=bool(meta.get("single_word", False)),
                lstrip=bool(meta.get("lstrip", False)),
                rstrip=bool(meta.get("rstrip", False)),
                normalized=bool(meta.get("normalized", False)),
                special=bool(meta.get("special", False)),
            )
            if meta.get("special", False):
                self._tokenizer.add_special_tokens([at])
            else:
                self._tokenizer.add_tokens([at])

        self._vocab: dict[str, int] = self._tokenizer.get_vocab()
        unk_tok = self.config.get("unk_token")
        if isinstance(unk_tok, dict):
            unk_tok = unk_tok.get("content")
        self.unk_token_id = self._vocab.get(unk_tok) if unk_tok else None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    def decision_token_id(self, token: str = DECISION_TOKEN) -> int:
        encoded = self.encode(token, add_special_tokens=False)
        marker = self._vocab.get(token)
        if marker is None or encoded != [marker] or marker == self.unk_token_id:
            raise ValueError(
                f"The checkpoint tokenizer must encode {token} as one trained token; "
                "use the tokenizer supplied with the aligned Jev checkpoint"
            )
        return marker
