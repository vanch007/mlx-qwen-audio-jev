# mlx-qwen-audio-jev

Pure Apple Silicon MLX port of [`FunAudioLLM/Qwen-Audio-3.1-Jev`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev) (`34.8B` MoE audio decision model) and [`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) (`927M` streaming audio decision model) with **zero runtime `torch`, `torchaudio`, `transformers`, or `scipy` dependencies**.

Upstream links: [Technical Report](https://arxiv.org/abs/2610.21614) · [Upstream Repository](https://github.com/QwenAudio/Qwen-Audio-Jev) · [Project Page](https://qwenaudio.github.io/qwen-audio-jev/)

## Pre-Quantized MLX Checkpoints (Hugging Face)

| Repository | Precision | Disk | Choice / Noul / Score (M3 Max) | 160 ms Stream Chunk | MLX Peak (`phys_footprint`) |
| --- | --- | ---: | ---: | ---: | ---: |
| [`vanch007/Qwen-Audio-3.1-Jev-MLX-4bit`](https://huggingface.co/vanch007/Qwen-Audio-3.1-Jev-MLX-4bit) | `4-bit` (`g64`, mixed `BF16`) | `19.910 GiB` | `998.3` / `1,289.0` / `1,513.0 ms` | — | `20.374` (`22.105`) `GiB` |
| [`vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-8bit`](https://huggingface.co/vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-8bit) | `8-bit` (`g64`) | `1.321 GiB` | `88.5` / `127.0` / `137.0 ms` | **`13.1 ms`** (`12.2×` RT) | **`1.567`** (**`2.841`**) `GiB` |
| [`vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-bf16`](https://huggingface.co/vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-bf16) | `BF16` | `1.755 GiB` | `94.9` / `83.2` / `124.8 ms` | `29.1 ms` | `2.018` (`3.348`) `GiB` |

> Shorthand model aliases `--model qwen-audio-3.1-jev` and `--model qwen-audio-3.1-jev-tiny` (plus `--quant 8` for Tiny) resolve locally to `./converted/` if present and otherwise download the corresponding `vanch007/*-MLX-*` Hugging Face checkpoint automatically. Passing a full HF ID such as `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` or `vanch007/Qwen-Audio-3.1-Jev-MLX-4bit` targets that exact repo.

## Highlights

- **100% Pure Apple Silicon MLX**: Custom Metal-accelerated `GatedDeltaNet` kernel, hybrid `3 × linear_attention + 1 × full_attention` decoder (`Qwen3.5` dense & `Qwen3.5-MoE` `SwitchGLU` with `mx.gather_qmm`), pure-MLX `WhisperFrontend` (`mx.fft.rfft` + `mel_filters.npz`), and direct Rust `tokenizers` loading with `tokenizer_config.json` added-token sync.
- **All Three Decision Primitives + Streaming**: Supports `Choice` (2–64 options), `Noul` (binary proposition probability), `Score` (2–10 ordered levels + `score_values` mapping), and 160 ms causal `Jev-Tiny` streaming (`--stream` and resident `JevStreamingSession` with incremental KV + FP32 SSM state caching).
- **Precision-Preserving 4-bit MoE Conversion**: Streams `FunAudioLLM/Qwen-Audio-3.1-Jev` shard-by-shard from Hugging Face (`22` shards, `64.92 GiB`), keeping `audio_encoder`, `audio_adaptor`, `jev_decision_head`, MoE routers (`mlp.gate`, `shared_expert_gate`), SSM gating (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`), `embed_tokens`, and norms in BF16 while quantizing large linear and routed `SwitchGLU` expert tensors to 4-bit MLX (`19.910 GiB` total on disk).
- **Exact FP32 `Qwen3_5RMSNorm` Math**: Evaluates `(1.0 + weight.float32)` in FP32 inside `Qwen3_5RMSNorm` instead of baking `+1.0` into BF16 weights, eliminating BF16 rounding drift at layer 0 (`layer_0 max_abs = 9e-6`, `layer_23 mean_abs = 6e-6` in FP32 vs PyTorch).

## Installation

```bash
git clone https://github.com/vanch007/mlx-qwen-audio-jev.git
cd mlx-qwen-audio-jev
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e .
```

Or install directly via pip:

```bash
pip install git+https://github.com/vanch007/mlx-qwen-audio-jev.git
```

Optional dev/parity extras (`torch`, `torchaudio`, `transformers>=5.3.0`, `pytest`) are only needed for running the test suite or cross-framework parity scripts (`pip install -e ".[dev]"` or `pip install -e ".[parity]"`).

## CLI Usage

```bash
# Choice (34.8B 4-bit via HF repo ID or shorthand --model qwen-audio-3.1-jev)
mlx-qwen-audio-jev \
  --model vanch007/Qwen-Audio-3.1-Jev-MLX-4bit \
  --audio path/to/audio.wav \
  --mode choice \
  --question "Listen to audio_0 and identify the instrument family." \
  --choices "bass,brass,flute,guitar,keyboard,mallet,organ,reed,string,vocal" \
  --json

# Noul (two-audio speaker verification)
mlx-qwen-audio-jev \
  --model vanch007/Qwen-Audio-3.1-Jev-MLX-4bit \
  --audio ref.wav cmp.wav \
  --audio-roles reference comparison \
  --mode noul \
  --question "Are audio_0 and audio_1 spoken by the same person?" \
  --choices '{"true":"Same speaker.","false":"Different speakers."}' \
  --json

# Score (1-5 speech quality with mapped_score using Jev-Tiny BF16)
mlx-qwen-audio-jev \
  --model vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-bf16 \
  --audio speech.wav \
  --mode score \
  --question "Rate the overall perceived speech quality of audio_0 from very poor to excellent." \
  --choices '["Very poor (1)","Poor (2)","Fair (3)","Good (4)","Excellent (5)"]' \
  --score-values '[1,2,3,4,5]' \
  --json

# Streaming (Jev-Tiny 8-bit, 160 ms chunks)
mlx-qwen-audio-jev \
  --model vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-8bit \
  --audio speech.wav \
  --mode noul \
  --question "Is human speech active now?" \
  --stream --pad-final-chunk --json

# Run upstream request JSON directly (or validate schema offline with --validate-only)
mlx-qwen-audio-jev --model qwen-audio-3.1-jev-tiny --input request.json --json
```

Supported flags: `--model`, `--audio`, `--audio-roles`, `--mode choice|noul|score`, `--question`, `--choices` / `--criteria`, `--score-values`, `--question-id`, `--stream`, `--pad-final-chunk`, `--quant 4|8`, `--dtype`, `--input`, `--output`, `--validate-only`, `--local-files-only`, `--json`.

## Python API

```python
from mlx_qwen_audio_jev import JevModel

# Non-streaming (34.8B 4-bit MoE)
model = JevModel("vanch007/Qwen-Audio-3.1-Jev-MLX-4bit")
result = model.predict(
    audio="audio.wav",
    task="choice",
    question="Which sound is most prominent in audio_0?",
    criteria=["Rain", "Road traffic", "Music", "Human speech"],
)

# Resident 160 ms streaming with incremental KV + FP32 SSM cache (Jev-Tiny 8-bit)
tiny = JevModel("vanch007/Qwen-Audio-3.1-Jev-Tiny-MLX-8bit")
session = tiny.streaming_session(task="noul", question="Is human speech active now?")
for chunk_2560_samples in audio_chunks:
    steps = session.push(chunk_2560_samples)
steps_end = session.finish(pad_final_chunk=True)
```

## Apple M3 Max Benchmarks

Measured in isolated subprocesses on **Apple M3 Max (128 GiB Unified Memory)** with zero background contention (`pmset -g therm`: no thermal or performance warning before or after). Full telemetry is saved in [`benchmarks/results.json`](benchmarks/results.json).

### `Qwen-Audio-3.1-Jev-Tiny` (`927M`)

| Backend / Format | Disk (GiB) | Cold Load (s) | Choice (ms) | Noul (ms) | Score (ms) | Stream File 22-chunk (ms) | Resident Session (ms / 160 ms chunk) | MLX Peak (GiB) | `phys_footprint` (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch CPU (`BF16`) | 1.75 | 0.838 | 10,525.8 | 13,193.4 | 19,402.5 | 7,534.3 | — | — | 0.582 |
| PyTorch MPS (`BF16`) | 1.75 | 1.269 | 296.9 | 380.1 | 377.3 | 412.3 | — | — | 3.388 |
| **MLX `BF16`** | 1.755 | **0.647** | **94.9** | **83.2** | **124.8** | **109.4** | **29.1** | 2.018 | 3.348 |
| **MLX `8-bit`** | 1.321 | 0.759 | **88.5** | 127.0 | 137.0 | **93.7** | **13.1** (`12.2×` RT) | **1.567** | **2.841** |

### `Qwen-Audio-3.1-Jev` (`34.8B` MoE)

| Format | Disk (GiB) | Cold Load (s) | Choice (ms) | Noul (ms) | Score (ms) | MLX Peak (GiB) | `phys_footprint` (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MLX `4-bit`** (`BF16` audio/heads/routers/embeds) | **19.910** | 31.78 (SSD cold) / 1.693 (cached) | **998.3** | **1,289.0** | **1,513.0** | **20.374** | **22.105** |

## Numerical Parity vs PyTorch (`transformers==5.3.0`)

- **`Jev-Tiny` FP32 vs PyTorch FP32**:
  - `Choice` / `Noul` / `Score`: `decision_state` max abs diff `2.6e-5`–`7.5e-5`; head logits max abs diff `2.4e-5`–`2.6e-5`.
  - `Streaming VAD` (22 chunks): `decision_state` max abs `7.46e-4`, probability max abs diff `9.78e-6` (`mean 9.23e-7`).
  - `Streaming SNR` (73 chunks): `decision_state` max abs `1.001e-3`, probability max abs diff `7.55e-5` (`mean 1.97e-6`).
- **`Jev-Tiny` MLX BF16 & 8-bit vs PyTorch MPS BF16**:
  - `input_ids` bit-exact (`100%`), `mel` cosine `0.999999999999`, `audio_embed` cosine `0.99995`–`0.99996`.
  - `BF16` task probability max abs diff: `0.00029` (Choice), `0.00019` (Noul), `0.0109` (Score).
  - `8-bit` task probability max abs diff: `0.00046` (Choice), `0.00078` (Noul), `0.0102` (Score).
- **`Jev 34.8B` Audio Encoder + Adaptor + Heads vs PyTorch** (verified directly on `part-00021` + `part-00022` on `choice.wav`):
  - `FP32`: `audio_encoder` mean abs `8.54e-5` (`cosine 0.9999990`), `audio_adaptor` mean abs `9.80e-5` (`cosine 0.99999996`).
  - `BF16`: `audio_adaptor` cosine `0.99965`, `choice_logits` cosine `0.99996`, `noul_logits` max abs `0.0`, `score_logits` cosine `0.99997`.

## Shard-by-Shard Conversion (`34.8B`)

For reproducing the disk-safe `4-bit` MoE checkpoint locally (~`22 GiB` peak headroom needed instead of `65 GiB`):

```bash
python scripts/convert_34b_remaining.py --output-dir ./converted/Jev-34.8B-4bit --bits 4 --min-free-gib 15
```

## License & Attribution

- Model weights (`FunAudioLLM/Qwen-Audio-3.1-Jev` and `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`, including converted MLX checkpoints) are licensed under **CC-BY-NC-SA-4.0** — see [`LICENSE`](LICENSE).
- Accompanying implementation code and third-party notices retain their upstream terms in [`LICENSE_CODE.txt`](LICENSE_CODE.txt), [`LICENSE_MEGATRON.txt`](LICENSE_MEGATRON.txt), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
