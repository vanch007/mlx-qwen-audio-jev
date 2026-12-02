"""Pure MLX Qwen3.5 & Qwen3.5-MoE hybrid backbone (GatedDeltaNet + GQA + SwitchGLU)."""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .config import JevTextConfig
from .gated_delta import gated_delta_update
from .switch_layers import SwitchGLU


class KVCache:
    """Lightweight dynamic KV cache for full-attention layers during streaming."""

    def __init__(self, step: int = 256):
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self.step = step

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            new_k = mx.zeros((B, n_kv_heads, n_steps * self.step, k_head_dim), dtype=keys.dtype)
            new_v = mx.zeros((B, n_kv_heads, n_steps * self.step, v_head_dim), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


class SSMCache:
    """Conv1d + recurrent state cache for GatedDeltaNet layers."""

    def __init__(self):
        self.conv_state: Optional[mx.array] = None
        self.ssm_state: Optional[mx.array] = None


class JevGatedRMSNorm(nn.Module):
    """FP32 norm/scale/gate before cast, matching PyTorch JevGatedRMSNorm (unshifted)."""

    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((size,))
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        normed = x_f * mx.rsqrt(mx.mean(x_f * x_f, axis=-1, keepdims=True) + self.eps)
        out = normed * self.weight.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        return out.astype(x.dtype)


class Qwen3_5RMSNorm(nn.Module):
    """Exact FP32 (1.0 + weight) RMSNorm matching Transformers Qwen3_5RMSNorm without BF16 rounding."""

    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.zeros((size,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        w = 1.0 + self.weight.astype(mx.float32)
        return mx.fast.rms_norm(x.astype(mx.float32), w, self.eps).astype(x.dtype)


def _l2_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, config: JevTextConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.dt_bias = mx.ones((self.num_v_heads,))
        self.A_log = mx.zeros((self.num_v_heads,))
        self.norm = JevGatedRMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[SSMCache] = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache.conv_state is not None:
            conv_state = cache.conv_state
        else:
            conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)

        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            cache.conv_state = conv_input[:, -(self.conv_kernel_size - 1) :]
        conv_out = nn.silu(self.conv1d(conv_input))

        q_raw, k_raw, v_raw = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q_raw.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k_raw.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v_raw.reshape(B, S, self.num_v_heads, self.head_v_dim)

        # Match PyTorch torch_chunk_gated_delta_rule L2 norm + 1/sqrt(head_k_dim)
        q = _l2_norm(q, eps=1e-6) * (self.head_k_dim ** -0.5)
        k = _l2_norm(k, eps=1e-6)

        state = (
            cache.ssm_state
            if (cache is not None and cache.ssm_state is not None)
            else (
                mx.zeros((B, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32)
                if cache is not None
                else None
            )
        )
        out, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state=state,
            mask=None,
            use_kernel=True,
        )
        if cache is not None:
            cache.ssm_state = state

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


class Qwen3_5Attention(nn.Module):
    def __init__(self, config: JevTextConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        rotary_dims = int(self.head_dim * config.partial_rotary_factor)
        self.rope = nn.RoPE(rotary_dims, traditional=False, base=config.rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[str | mx.array] = None,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q_out = self.q_proj(x).reshape(B, L, self.num_attention_heads, self.head_dim * 2)
        queries, gate = mx.split(q_out, 2, axis=-1)
        gate = gate.reshape(B, L, -1)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(
            self.k_proj(x).reshape(B, L, self.num_key_value_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        values = self.v_proj(x).reshape(B, L, self.num_key_value_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class Qwen3_5MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5SparseMoeBlock(nn.Module):
    def __init__(self, config: JevTextConfig):
        super().__init__()
        dim = config.hidden_size
        self.norm_topk_prob = config.norm_topk_prob
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(dim, self.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dim, config.moe_intermediate_size, self.num_experts)
        self.shared_expert = Qwen3_5MLP(dim, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        shared_y = self.shared_expert(x)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        return y + shared_y


class DecoderLayer(nn.Module):
    def __init__(self, config: JevTextConfig, layer_idx: int):
        super().__init__()
        if config.layer_types and layer_idx < len(config.layer_types):
            self.is_linear = config.layer_types[layer_idx] == "linear_attention"
        else:
            self.is_linear = (layer_idx + 1) % config.full_attention_interval != 0

        if self.is_linear:
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = Qwen3_5Attention(config)

        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if config.num_experts > 0:
            self.mlp = Qwen3_5SparseMoeBlock(config)
        else:
            self.mlp = Qwen3_5MLP(config.hidden_size, config.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[str | mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if self.is_linear:
            r = self.linear_attn(self.input_layernorm(x), cache=cache)
        else:
            r = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3_5Backbone(nn.Module):
    """Shared hybrid Qwen3.5 / Qwen3.5-MoE text decoder."""

    def __init__(self, config: JevTextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def make_cache(self) -> list[Any]:
        return [SSMCache() if layer.is_linear else KVCache() for layer in self.layers]

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        *,
        inputs_embeds: Optional[mx.array] = None,
        cache: Optional[list[Any]] = None,
    ) -> mx.array:
        if inputs_embeds is None:
            if inputs is None:
                raise ValueError("Provide inputs or inputs_embeds")
            hidden_states = self.embed_tokens(inputs)
        else:
            hidden_states = inputs_embeds

        L = hidden_states.shape[1]
        if cache is None:
            cache = [None] * len(self.layers)
            fa_mask = "causal" if L > 1 else None
        else:
            fa_mask = "causal" if L > 1 else None

        for layer, layer_cache in zip(self.layers, cache):
            hidden_states = layer(
                hidden_states,
                mask=None if layer.is_linear else fa_mask,
                cache=layer_cache,
            )

        return self.norm(hidden_states)
