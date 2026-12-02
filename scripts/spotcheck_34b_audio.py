"""Spot-check 34.8B JevAudioEncoder + JevAudioAdaptor + JevDecisionHeads parity vs PyTorch on shards 21 & 22."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import numpy as np

from mlx_qwen_audio_jev.audio import WhisperFrontend, load_audio
from mlx_qwen_audio_jev.audio_encoder import JevAudioAdaptor, JevAudioEncoder
from mlx_qwen_audio_jev.config import JevConfig
from mlx_qwen_audio_jev.model import JevDecisionHeads, sanitize_weights


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-dir", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--pt-python", type=Path, required=True)
    parser.add_argument("--upstream-repo", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # 1. Compute PyTorch reference in isolated subprocess
    ref_npz = args.shards_dir / "_pt_audio_34b_ref.npz"
    pt_code = f"""
import json, sys, numpy as np, torch
from safetensors.torch import load_file
sys.path.insert(0, {str(args.upstream_repo / 'src')!r})
sys.path.insert(0, {str(args.upstream_repo / 'third_party' / 'runtime' / 'FunASR')!r})
from qwen_audio_jev.hf.audio_jev import JevAudioEncoder, JevAudioAdaptor
from qwen_audio_jev.hf.modeling_jev import JevDecisionHeads
from qwen_audio_jev.hf.configuration_jev import JevConfig
from funasr.frontends.whisper_frontend import WhisperFrontend
from funasr.utils.load_utils import load_audio

cfg = JevConfig.from_dict(json.load(open({str(args.meta_dir / 'config.json')!r})))
enc = JevAudioEncoder(cfg.audio_config).to(torch.bfloat16)
adp = JevAudioAdaptor(cfg.audio_config, cfg.hidden_size).to(torch.bfloat16)
heads = JevDecisionHeads(cfg).to(torch.bfloat16)

weights = {{}}
for fn in ('part-00021.safetensors', 'part-00022.safetensors'):
    weights.update(load_file(str({str(args.shards_dir)!r} + '/' + fn)))
enc.load_state_dict({{k.split('audio_encoder.', 1)[1]: v for k, v in weights.items() if k.startswith('audio_encoder.')}}, strict=True)
adp.load_state_dict({{k.split('audio_adaptor.', 1)[1]: v for k, v in weights.items() if k.startswith('audio_adaptor.')}}, strict=True)
heads.load_state_dict({{k.split('jev_decision_head.', 1)[1]: v for k, v in weights.items() if k.startswith('jev_decision_head.')}}, strict=True)
enc.eval(); adp.eval(); heads.eval()

wav = load_audio({str(args.audio)!r}, duration=-1.0)
fe = WhisperFrontend(filters_path={str(args.meta_dir / 'mel_filters.npz')!r})
with torch.inference_mode():
    mel, mel_len = fe(wav[None, :], [wav.numel()])
    speech = mel[0].transpose(0, 1).contiguous().unsqueeze(0).to(torch.bfloat16)
    e_out, e_len = enc(speech, mel_len)
    a_out, a_len = adp(e_out, e_len)
    c_log = heads.choice(a_out[:, -1, :])
    n_log = heads.noul(a_out[:, -1, :]).squeeze(-1)
    s_log = heads.score(a_out[:, -1, :])

    # Also FP32 check
    enc32, adp32 = enc.float(), adp.float()
    e32, el32 = enc32(speech.float(), mel_len)
    a32, _ = adp32(e32, el32)

np.savez({str(ref_npz)!r},
    mel=mel[0].transpose(0, 1).numpy(),
    enc_bf16=e_out.float().numpy(),
    adp_bf16=a_out.float().numpy(),
    choice_bf16=c_log.float().numpy(),
    noul_bf16=n_log.float().numpy(),
    score_bf16=s_log.float().numpy(),
    enc_fp32=e32.numpy(),
    adp_fp32=a32.numpy(),
)
"""
    subprocess.run([str(args.pt_python), "-c", pt_code], check=True)
    ref = np.load(ref_npz)

    # 2. Run pure MLX 34.8B JevAudioEncoder + JevAudioAdaptor + JevDecisionHeads
    cfg = JevConfig.from_pretrained(args.meta_dir)
    weights: dict[str, mx.array] = {}
    for fn in ("part-00021.safetensors", "part-00022.safetensors"):
        raw = mx.load(str(args.shards_dir / fn))
        san = sanitize_weights(
            {
                k: v
                for k, v in raw.items()
                if k.startswith(("audio_encoder.", "audio_adaptor.", "jev_decision_head."))
            },
            cfg,
            already_mlx=False,
        )
        weights.update(san)

    enc_mx = JevAudioEncoder(cfg.audio_config)
    adp_mx = JevAudioAdaptor(cfg.audio_config, cfg.hidden_size)
    heads_mx = JevDecisionHeads(cfg)
    enc_mx.load_weights([(k.split("audio_encoder.", 1)[1], v) for k, v in weights.items() if k.startswith("audio_encoder.")], strict=True)
    adp_mx.load_weights([(k.split("audio_adaptor.", 1)[1], v) for k, v in weights.items() if k.startswith("audio_adaptor.")], strict=True)
    heads_mx.load_weights([(k.split("jev_decision_head.", 1)[1], v) for k, v in weights.items() if k.startswith("jev_decision_head.")], strict=True)
    enc_mx.eval(); adp_mx.eval(); heads_mx.eval()

    wav_mx = load_audio(args.audio)
    fe_mx = WhisperFrontend(args.meta_dir / "mel_filters.npz")
    mel_mx, mel_len_mx = fe_mx(wav_mx[None, :], [wav_mx.size])
    speech_bf16 = mel_mx[0].transpose(1, 0)[None, :, :].astype(mx.bfloat16)
    e_mx, e_len_mx = enc_mx(speech_bf16, mel_len_mx)
    a_mx, _ = adp_mx(e_mx, e_len_mx)
    c_mx = heads_mx.choice(a_mx[:, -1, :])
    n_mx = heads_mx.noul(a_mx[:, -1, :]).squeeze(-1)
    s_mx = heads_mx.score(a_mx[:, -1, :])
    mx.eval(mel_mx, e_mx, a_mx, c_mx, n_mx, s_mx)

    # Also FP32 parity check
    enc_mx.update({k: v.astype(mx.float32) if hasattr(v, "astype") else v for k, v in enc_mx.parameters().items()} if False else {})
    from mlx.utils import tree_map
    enc_mx.update(tree_map(lambda x: x.astype(mx.float32), enc_mx.parameters()))
    adp_mx.update(tree_map(lambda x: x.astype(mx.float32), adp_mx.parameters()))
    e32_mx, e32_len_mx = enc_mx(mel_mx[0].transpose(1, 0)[None, :, :], mel_len_mx)
    a32_mx, _ = adp_mx(e32_mx, e32_len_mx)
    mx.eval(e32_mx, a32_mx)

    def cmp(a_arr: np.ndarray, b_arr: np.ndarray) -> dict[str, float]:
        diff = np.abs(a_arr.astype(np.float64) - b_arr.astype(np.float64))
        return {
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "cosine": _cosine(a_arr, b_arr),
        }

    report = {
        "audio": str(args.audio),
        "mel": cmp(np.asarray(mel_mx[0].transpose(1, 0)), ref["mel"]),
        "bf16": {
            "audio_encoder": cmp(np.asarray(e_mx.astype(mx.float32)), ref["enc_bf16"]),
            "audio_adaptor": cmp(np.asarray(a_mx.astype(mx.float32)), ref["adp_bf16"]),
            "choice_logits": cmp(np.asarray(c_mx.astype(mx.float32)), ref["choice_bf16"]),
            "noul_logits": cmp(np.asarray(n_mx.astype(mx.float32)), ref["noul_bf16"]),
            "score_logits": cmp(np.asarray(s_mx.astype(mx.float32)), ref["score_bf16"]),
        },
        "fp32": {
            "audio_encoder": cmp(np.asarray(e32_mx), ref["enc_fp32"]),
            "audio_adaptor": cmp(np.asarray(a32_mx), ref["adp_fp32"]),
        },
    }
    ref_npz.unlink(missing_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
