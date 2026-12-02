# Code and asset notices

The model-weight license is CC BY-NC-SA 4.0. This notice preserves the separate
provenance and licenses of accompanying implementation code and assets.

- The Jev HF implementation is distributed with the Qwen-Audio-Jev inference
  repository. Its MIT license is included as `LICENSE_CODE.txt`.
- `audio_jev.py` is adapted from the Megatron-based audio encoder/adaptor.
  Its NVIDIA copyright and modification notice are retained in that file;
  the original license is included as `LICENSE_MEGATRON.txt`.
- The Qwen tokenizer vocabulary, merges, tokenizer configuration and chat
  template are retained from their source distributions. The full source and
  asset provenance and notices are maintained in the inference repository's
  `THIRD_PARTY_NOTICES.md` and `third_party/` directory.
- Transformers, PyTorch and other installed runtime dependencies retain their
  respective licenses. They are not included as pretrained weight tensors.

Inference source and full notices:
https://github.com/QwenAudio/Qwen-Audio-Jev
