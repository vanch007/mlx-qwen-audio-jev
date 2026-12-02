"""Pure Apple Silicon MLX audio encoders and adaptor for Qwen-Audio-3.1-Jev and Tiny."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import JevAudioConfig


def valid_mask(lengths: mx.array, size: int) -> mx.array:
    return mx.arange(size)[None, :] < lengths[:, None]


def _bool_to_additive_mask(mask: mx.array, dtype: mx.Dtype) -> mx.array:
    """Convert boolean mask (True = attend, False = mask out) to additive float mask."""
    return mx.where(mask, mx.array(0.0, dtype=dtype), mx.array(-1e9, dtype=dtype))


class Conv1dSubsample(nn.Module):
    """Stride-2 Conv1d matching HF wrapper key `conv1.conv` / `conv2.conv`."""

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, kernel_size=3, stride=2, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(x)


class AudioAttention(nn.Module):
    """34.8B audio encoder attention with FSMN depthwise conv memory and NeoX RoPE."""

    def __init__(self, size: int, heads: int, kernel_size: int, rope_theta: float):
        super().__init__()
        self.heads = heads
        self.head_dim = size // heads
        self.scale = self.head_dim ** -0.5
        self.rope_theta = rope_theta
        self.query = nn.Linear(size, size, bias=True)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, size, bias=True)
        self.out = nn.Linear(size, size, bias=True)
        self.fsmn_block = nn.Conv1d(
            size, size, kernel_size=kernel_size, groups=size, bias=False, padding=0
        )
        self.padding = (kernel_size - 1) // 2

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        B, T, size = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        mask_exp = mask[..., None]
        v_masked = mx.where(mask_exp, v, mx.array(0.0, dtype=v.dtype))
        fsmn_in = mx.pad(v_masked, [(0, 0), (self.padding, self.padding), (0, 0)])
        memory = self.fsmn_block(fsmn_in) + v_masked
        memory = mx.where(mask_exp, memory, mx.array(0.0, dtype=v.dtype))

        q = q.reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v_h = v.reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        attn_mask = _bool_to_additive_mask(mask[:, None, None, :], q.dtype)
        result = mx.fast.scaled_dot_product_attention(q, k, v_h, scale=self.scale, mask=attn_mask)
        result = mx.where(mask[:, None, :, None], result, mx.array(0.0, dtype=result.dtype))
        result = result.transpose(0, 2, 1, 3).reshape(B, T, size)
        return self.out(result) + memory


class AudioMLP(nn.Module):
    """Matches HF nn.Sequential(Linear, GELU, Linear) keys `mlp.0`, `mlp.2` via sanitize."""

    def __init__(self, size: int):
        super().__init__()
        self.fc1 = nn.Linear(size, size * 4, bias=True)
        self.fc2 = nn.Linear(size * 4, size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class AudioEncoderLayer(nn.Module):
    def __init__(self, config: JevAudioConfig):
        super().__init__()
        size = config.encoder_dim
        self.attn = AudioAttention(size, config.attention_heads, config.kernel_size, config.rope_theta)
        self.attn_ln = nn.LayerNorm(size)
        self.mlp = AudioMLP(size)
        self.mlp_ln = nn.LayerNorm(size)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.attn(self.attn_ln(x), mask)
        return x + self.mlp(self.mlp_ln(x))


class JevAudioEncoder(nn.Module):
    """34.8B audio encoder (Conv1d x2 + 32 FSMN/RoPE Conformer-style layers)."""

    def __init__(self, config: JevAudioConfig):
        super().__init__()
        size = config.encoder_dim
        self.conv1 = Conv1dSubsample(config.input_size, size)
        self.conv2 = Conv1dSubsample(size, size)
        self.blocks = [AudioEncoderLayer(config) for _ in range(config.num_blocks)]
        self.ln_post = nn.LayerNorm(size)

    def __call__(self, speech: mx.array, lengths: mx.array) -> tuple[mx.array, mx.array]:
        # speech: [B, frames, 128]
        x = nn.gelu(self.conv1(speech))
        x = nn.gelu(self.conv2(x))
        lengths = ((lengths + 1) // 2 + 1) // 2
        mask = valid_mask(lengths, x.shape[1])
        for block in self.blocks:
            x = block(x, mask)
        return self.ln_post(x), lengths


class TinyQwen3Attention(nn.Module):
    def __init__(self, config: JevAudioConfig):
        super().__init__()
        self.n_heads = config.attention_heads
        self.n_kv_heads = config.kv_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.rope_theta = config.rope_theta
        size = config.encoder_dim

        self.q_proj = nn.Linear(size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        attn_mask = _bool_to_additive_mask(mask, q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, T, -1))


class TinyQwen3MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyQwen3DecoderLayer(nn.Module):
    def __init__(self, config: JevAudioConfig):
        super().__init__()
        size = config.encoder_dim
        self.self_attn = TinyQwen3Attention(config)
        self.mlp = TinyQwen3MLP(size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(size, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class JevTinyAudioEncoder(nn.Module):
    """Tiny block-causal Qwen3 audio encoder (Conv1d x2 + 5 Qwen3 layers)."""

    def __init__(self, config: JevAudioConfig):
        super().__init__()
        size = config.encoder_dim
        self.conv1 = Conv1dSubsample(config.input_size, config.conv_dim)
        self.conv2 = Conv1dSubsample(config.conv_dim, size)
        self.block_size = config.block_causal_size
        self.layers = [TinyQwen3DecoderLayer(config) for _ in range(config.num_blocks)]
        self.norm = nn.RMSNorm(size, eps=config.rms_norm_eps)

    def __call__(self, speech: mx.array, lengths: mx.array) -> tuple[mx.array, mx.array]:
        x = nn.gelu(self.conv1(speech))
        x = nn.gelu(self.conv2(x))
        lengths = ((lengths + 1) // 2 + 1) // 2
        T = x.shape[1]
        valid = valid_mask(lengths, T)
        positions = mx.arange(T)
        blocks = positions // self.block_size
        attention_mask = valid[:, None, None, :] & (blocks[None, None, None, :] <= blocks[None, None, :, None])
        for layer in self.layers:
            x = layer(x, attention_mask)
        out = self.norm(x)
        out = mx.where(valid[..., None], out, mx.array(0.0, dtype=out.dtype))
        return out, lengths


class AdaptorAttention(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = size // heads
        self.scale = self.head_dim ** -0.5
        self.w_qs = nn.Linear(size, size, bias=True)
        self.w_ks = nn.Linear(size, size, bias=True)
        self.w_vs = nn.Linear(size, size, bias=True)
        self.linear = nn.Linear(size, size, bias=True)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        B, T, size = x.shape
        q = self.w_qs(x).reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.w_ks(x).reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.w_vs(x).reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        valid = mask[:, None, None, :]
        scores = mx.where(valid, scores, mx.array(-float("inf"), dtype=scores.dtype))
        probs = mx.softmax(scores, axis=-1)
        probs = mx.where(valid, probs, mx.array(0.0, dtype=probs.dtype))
        out = (probs @ v).transpose(0, 2, 1, 3).reshape(B, T, size)
        return self.linear(out)


class AdaptorFeedForward(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.w_1 = nn.Linear(size, size // 4, bias=True)
        self.w_2 = nn.Linear(size // 4, size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_2(nn.relu(self.w_1(x)))


class AudioAdaptorLayer(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.self_attn = AdaptorAttention(size, heads)
        self.feed_forward = AdaptorFeedForward(size)
        self.norm1 = nn.LayerNorm(size, eps=1e-12)
        self.norm2 = nn.LayerNorm(size, eps=1e-12)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.self_attn(self.norm1(x), mask)
        return x + self.feed_forward(self.norm2(x))


class JevAudioAdaptor(nn.Module):
    def __init__(self, config: JevAudioConfig, hidden_size: int):
        super().__init__()
        self.k = config.adaptor_downsample_rate
        self.linear1 = nn.Linear(config.encoder_dim * self.k, config.adaptor_ffn_dim, bias=True)
        self.linear2 = nn.Linear(config.adaptor_ffn_dim, hidden_size, bias=True)
        self.blocks = [
            AudioAdaptorLayer(hidden_size, config.adaptor_attention_heads)
            for _ in range(config.adaptor_num_layers)
        ]

    def __call__(self, x: mx.array, lengths: mx.array) -> tuple[mx.array, mx.array]:
        B, T, size = x.shape
        chunks = (T + self.k - 1) // self.k
        pad_t = chunks * self.k - T
        if pad_t > 0:
            x = mx.pad(x, [(0, 0), (0, pad_t), (0, 0)])
        x = x.reshape(B, chunks, size * self.k)
        x = self.linear2(nn.relu(self.linear1(x)))
        lengths = (lengths + self.k - 1) // self.k
        mask = valid_mask(lengths, chunks)
        for block in self.blocks:
            x = block(x, mask)
        return x, lengths
