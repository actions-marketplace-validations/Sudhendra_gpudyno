"""Verified EAGLE-3 (`LlamaForCausalLMEagle3`) PyTorch architecture, LoRA adapter,
and zero-overhead native `safetensors` checkpoint loader/exporter.

Ground-truth tensor schema verified directly against live HuggingFace checkpoints
and upstream SGLang / vLLM / SpecForge source code (Zero-Gimmicks Charter):

  1. `AngelSlim/Qwen3-8B_eagle3` (`pytorch_model.bin`, 15 tensors, BF16):
       d2t                                      : int64   [32000]
       t2d                                      : bool    [151936]
       fc.weight                                : bf16    [4096, 12288]
       midlayer.input_layernorm.weight          : bf16    [4096]
       midlayer.hidden_norm.weight              : bf16    [4096]
       midlayer.self_attn.q_proj.weight         : bf16    [4096, 8192]
       midlayer.self_attn.k_proj.weight         : bf16    [1024, 8192]
       midlayer.self_attn.v_proj.weight         : bf16    [1024, 8192]
       midlayer.self_attn.o_proj.weight         : bf16    [4096, 4096]
       midlayer.post_attention_layernorm.weight : bf16    [4096]
       midlayer.mlp.gate_proj.weight            : bf16    [12288, 4096]
       midlayer.mlp.up_proj.weight              : bf16    [12288, 4096]
       midlayer.mlp.down_proj.weight            : bf16    [4096, 12288]
       norm.weight                              : bf16    [4096]
       lm_head.weight                           : bf16    [32000, 4096]
     (`embed_tokens` is omitted and shared from the frozen target model.)

  2. `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (`pytorch_model.bin`, 15 tensors, FP16):
     Identical 15 key names (`vocab_size=128256`, `intermediate_size=14336`).

  3. Target auxiliary hidden-state layer capture (verified in SGLang
     `python/sglang/srt/models/{qwen3,llama}.py` & SpecForge `auxiliary.py`):
       - Default 0-indexed decoder layer outputs: `(1, L // 2 - 1, L - 4)`
       - Corresponding HuggingFace `outputs.hidden_states` indices (where index 0
         is `embed_tokens` and index `k + 1` is output of layer `k`):
         `(2, L // 2, L - 3)` — matching SGLang `layers_to_capture = [2, L // 2, L - 3]`.

  4. Forward order in layer 0 (verified in SGLang & vLLM `llama_eagle3.py`):
       - `residual = hidden_states` (or after `hidden_norm` if `norm_before_residual=True`)
       - `cat = torch.cat([input_layernorm(embeds), hidden_norm(hidden_states)], dim=-1)`
       - `attn_out -> residual = residual + attn_out -> post_attention_layernorm -> mlp`
       - `hidden_prenorm = residual + mlp_out`
       - `hidden_normed = norm(hidden_prenorm)`
       - `logits = lm_head(hidden_normed)`
       - Recurrent feedback to next TTT step: `hidden_normed` if `norm_output` else `hidden_prenorm`.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

# Verified 15-key canonical layout from AngelSlim/Qwen3-8B_eagle3 and yuhuili/EAGLE3-LLaMA3.1-Instruct-8B
EAGLE3_CANONICAL_15_KEYS: tuple[str, ...] = (
    "d2t",
    "t2d",
    "fc.weight",
    "midlayer.input_layernorm.weight",
    "midlayer.hidden_norm.weight",
    "midlayer.self_attn.q_proj.weight",
    "midlayer.self_attn.k_proj.weight",
    "midlayer.self_attn.v_proj.weight",
    "midlayer.self_attn.o_proj.weight",
    "midlayer.post_attention_layernorm.weight",
    "midlayer.mlp.gate_proj.weight",
    "midlayer.mlp.up_proj.weight",
    "midlayer.mlp.down_proj.weight",
    "norm.weight",
    "lm_head.weight",
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "fc",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_DTYPE_NAME_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(name: str | torch.dtype | None) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    if not name:
        return torch.bfloat16
    return _DTYPE_NAME_MAP.get(str(name).lower().strip(), torch.bfloat16)


def resolve_aux_hidden_state_layer_ids(
    config: "Eagle3DraftConfig | dict[str, Any]",
    target_num_hidden_layers: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return `(decoder_layer_ids, hf_hidden_state_indices)` for frozen target tapping.

    - `decoder_layer_ids`: 0-indexed transformer decoder layers whose OUTPUT is captured.
      Matches SGLang `set_eagle3_layers_to_capture` and SpecForge `read_auxiliary`:
      default `(1, L // 2 - 1, L - 4)` when `L >= 6`.
    - `hf_hidden_state_indices`: indices into HuggingFace `outputs.hidden_states`
      (`lid + 1`, since `hidden_states[0]` is `embed_tokens`).
    """
    explicit: Any = None
    if isinstance(config, Eagle3DraftConfig):
        explicit = config.aux_hidden_state_layer_ids
    elif isinstance(config, dict):
        ec = config.get("eagle_config") or {}
        explicit = ec.get("eagle_aux_hidden_state_layer_ids", config.get("eagle_aux_hidden_state_layer_ids"))

    if explicit is not None:
        decoder_ids = tuple(int(i) for i in explicit)
    else:
        L = int(target_num_hidden_layers)
        if L >= 6:
            decoder_ids = (1, L // 2 - 1, L - 4)
        elif L >= 3:
            # Deterministic non-negative fallback strictly for tiny synthetic CPU test models
            decoder_ids = (0, L // 2, L - 1)
        else:
            raise ValueError(f"target_num_hidden_layers must be >= 3 for 3-aux EAGLE-3, got {L}")

    for lid in decoder_ids:
        if lid < 0 or lid >= target_num_hidden_layers:
            raise ValueError(
                f"aux decoder layer id {lid} out of bounds for target_num_hidden_layers={target_num_hidden_layers}"
            )
    hf_indices = tuple(lid + 1 for lid in decoder_ids)
    return decoder_ids, hf_indices


@dataclass
class Eagle3DraftConfig:
    """Configuration for `LlamaForCausalLMEagle3`, parsed directly from HF `config.json`."""

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    draft_vocab_size: int
    head_dim: int = 0
    target_hidden_size: int = 0
    num_hidden_layers: int = 1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 40960
    hidden_act: str = "silu"
    attention_bias: bool = False
    fc_bias: bool = False
    tie_word_embeddings: bool = False
    norm_before_fc: bool = False
    fc_norm: bool = False
    norm_output: bool = False
    norm_before_residual: bool = False
    num_aux_hidden_states: int = 3
    aux_hidden_state_layer_ids: tuple[int, ...] | None = None
    torch_dtype: str = "bfloat16"
    architectures: list[str] = field(default_factory=lambda: ["LlamaForCausalLMEagle3"])
    raw_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.head_dim <= 0:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.target_hidden_size <= 0:
            self.target_hidden_size = self.hidden_size

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Eagle3DraftConfig":
        ec = raw.get("eagle_config") or {}
        layer_ids = ec.get("eagle_aux_hidden_state_layer_ids", raw.get("eagle_aux_hidden_state_layer_ids"))
        aux_ids = tuple(int(x) for x in layer_ids) if layer_ids else None
        num_aux = raw.get("num_aux_hidden_states")
        if num_aux is None:
            num_aux = len(aux_ids) if aux_ids else 3

        hidden_size = int(raw["hidden_size"])
        num_heads = int(raw["num_attention_heads"])
        head_dim = int(raw["head_dim"]) if raw.get("head_dim") else (hidden_size // num_heads)
        vocab_size = int(raw["vocab_size"])
        draft_vocab = int(raw["draft_vocab_size"]) if raw.get("draft_vocab_size") else vocab_size

        return cls(
            hidden_size=hidden_size,
            target_hidden_size=int(raw.get("target_hidden_size") or hidden_size),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw.get("num_hidden_layers", 1)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", num_heads)),
            head_dim=head_dim,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 40960)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            attention_bias=bool(raw.get("attention_bias", False)),
            fc_bias=bool(raw.get("bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            norm_before_fc=bool(ec.get("norm_before_fc", raw.get("norm_before_fc", False))),
            fc_norm=bool(raw.get("fc_norm", raw.get("use_aux_norm", False))),
            norm_output=bool(raw.get("norm_output", False)),
            norm_before_residual=bool(raw.get("norm_before_residual", False)),
            num_aux_hidden_states=int(num_aux),
            aux_hidden_state_layer_ids=aux_ids,
            torch_dtype=str(raw.get("torch_dtype", "bfloat16")),
            architectures=list(raw.get("architectures") or ["LlamaForCausalLMEagle3"]),
            raw_config=copy.deepcopy(raw),
        )

    def to_export_config(self) -> dict[str, Any]:
        """Produce export `config.json` preserving all original HF fields."""
        cfg = copy.deepcopy(self.raw_config) if self.raw_config else {}
        cfg.setdefault("model_type", "llama")
        cfg["architectures"] = ["LlamaForCausalLMEagle3"]
        cfg["hidden_size"] = self.hidden_size
        if self.target_hidden_size != self.hidden_size:
            cfg["target_hidden_size"] = self.target_hidden_size
        cfg["intermediate_size"] = self.intermediate_size
        cfg["num_hidden_layers"] = self.num_hidden_layers
        cfg["num_attention_heads"] = self.num_attention_heads
        cfg["num_key_value_heads"] = self.num_key_value_heads
        cfg["head_dim"] = self.head_dim
        cfg["vocab_size"] = self.vocab_size
        cfg["draft_vocab_size"] = self.draft_vocab_size
        cfg["rms_norm_eps"] = self.rms_norm_eps
        cfg["rope_theta"] = self.rope_theta
        cfg["max_position_embeddings"] = self.max_position_embeddings
        cfg["hidden_act"] = self.hidden_act
        cfg["attention_bias"] = self.attention_bias
        cfg["tie_word_embeddings"] = self.tie_word_embeddings
        cfg["torch_dtype"] = self.torch_dtype
        if self.aux_hidden_state_layer_ids is not None:
            ec = dict(cfg.get("eagle_config") or {})
            ec["eagle_aux_hidden_state_layer_ids"] = list(self.aux_hidden_state_layer_ids)
            cfg["eagle_config"] = ec
        return cfg


@dataclass
class CheckpointKeyLayout:
    """Records exact source checkpoint tensor naming, dtypes, and shapes for 1:1 round-trip export."""

    layer_style: str = "midlayer"  # "midlayer" (AngelSlim/yuhuili) | "layers" (SGLang/SpecForge)
    root_prefix: str = ""  # "" | "model."
    has_embed_tokens: bool = False
    has_d2t: bool = True
    has_t2d: bool = True
    tensor_dtypes: dict[str, torch.dtype] = field(default_factory=dict)
    tensor_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    original_keys: list[str] = field(default_factory=list)


class RMSNorm(nn.Module):
    """Llama/SGLang/vLLM-exact RMSNorm computed in fp32 and cast back to input dtype."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(orig_dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply standard Llama rotary position embeddings for arbitrary [B, S] positions."""
    # positions: [B, S], inv_freq: [D/2] -> freqs: [B, S, D/2]
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq.to(torch.float32).view(1, 1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)  # [B, S, D]
    cos = emb.cos().unsqueeze(1).to(q.dtype)  # [B, 1, S, D]
    sin = emb.sin().unsqueeze(1).to(q.dtype)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class Eagle3Attention(nn.Module):
    """GQA self-attention with 2*H input on layer 0 and differentiable KV prefix support."""

    def __init__(self, config: Eagle3DraftConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        in_dim = 2 * config.hidden_size if layer_idx == 0 else config.hidden_size

        self.q_proj = nn.Linear(in_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_prefix: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k_new = _apply_rope(q, k_new, positions, self.inv_freq)

        if kv_prefix is not None:
            k_full = torch.cat([kv_prefix[0], k_new], dim=2)
            v_full = torch.cat([kv_prefix[1], v_new], dim=2)
        else:
            k_full = k_new
            v_full = v_new

        if self.num_kv_groups > 1:
            k_attn = k_full.repeat_interleave(self.num_kv_groups, dim=1)
            v_attn = v_full.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_attn = k_full
            v_attn = v_full

        is_causal = attn_mask is None and kv_prefix is None
        attn_out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out), (k_new, v_new)


class Eagle3MLP(nn.Module):
    """SwiGLU MLP matching LlamaMLP."""

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DecoderLayer(nn.Module):
    """Single EAGLE-3 decoder layer matching SGLang & vLLM `LlamaDecoderLayer`."""

    def __init__(self, config: Eagle3DraftConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm_before_residual = config.norm_before_residual
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Eagle3Attention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Eagle3MLP(config)

    def forward(
        self,
        embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_prefix: tuple[torch.Tensor, torch.Tensor] | None = None,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.layer_idx == 0:
            if self.norm_before_residual:
                h_norm = self.hidden_norm(hidden_states)
                residual = h_norm
            else:
                residual = hidden_states
                h_norm = self.hidden_norm(hidden_states)
            e_norm = self.input_layernorm(embeds)
            attn_in = torch.cat([e_norm, h_norm], dim=-1)
        else:
            residual = hidden_states if residual is None else (hidden_states + residual)
            attn_in = self.hidden_norm(residual)

        attn_out, present_kv = self.self_attn(
            attn_in,
            positions=positions,
            attn_mask=attn_mask,
            kv_prefix=kv_prefix,
        )
        residual = residual + attn_out
        mlp_in = self.post_attention_layernorm(residual)
        mlp_out = self.mlp(mlp_in)
        return mlp_out, residual, present_kv


class Eagle3DraftModel(nn.Module):
    """Native PyTorch `LlamaForCausalLMEagle3` draft model matching SGLang and vLLM."""

    def __init__(self, config: Eagle3DraftConfig, *, include_embed_tokens: bool = False) -> None:
        super().__init__()
        self.config = config
        fc_in = config.target_hidden_size * config.num_aux_hidden_states

        self.input_norm: RMSNorm | None = (
            RMSNorm(fc_in, eps=config.rms_norm_eps) if config.norm_before_fc else None
        )
        self.fc_norm: nn.ModuleList | None = (
            nn.ModuleList(
                [RMSNorm(config.target_hidden_size, eps=config.rms_norm_eps) for _ in range(config.num_aux_hidden_states)]
            )
            if config.fc_norm
            else None
        )
        self.fc = nn.Linear(fc_in, config.hidden_size, bias=config.fc_bias)
        self.layers = nn.ModuleList(
            [Eagle3DecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)
        self.embed_tokens: nn.Embedding | None = (
            nn.Embedding(config.vocab_size, config.hidden_size) if include_embed_tokens else None
        )

        # Draft <-> target vocabulary mapping buffers (non-trainable; preserved on export)
        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.ones(config.vocab_size, dtype=torch.bool))
        self._has_vocab_mapping = config.draft_vocab_size != config.vocab_size

    @property
    def hot_token_ids(self) -> torch.Tensor:
        """Target vocabulary token IDs corresponding to draft indices `0..draft_vocab_size-1`."""
        if not self._has_vocab_mapping:
            return torch.arange(self.config.draft_vocab_size, device=self.d2t.device, dtype=torch.long)
        return self.d2t + torch.arange(self.config.draft_vocab_size, device=self.d2t.device, dtype=torch.long)

    def build_target_to_draft_index(self) -> torch.Tensor:
        """Return int64 tensor `[vocab_size]` mapping target token ID -> draft vocab index (`-1` if OOV)."""
        device = self.d2t.device
        mapping = torch.full((self.config.vocab_size,), -1, dtype=torch.long, device=device)
        hot_ids = self.hot_token_ids
        draft_idx = torch.arange(self.config.draft_vocab_size, dtype=torch.long, device=device)
        valid = (hot_ids >= 0) & (hot_ids < self.config.vocab_size)
        mapping[hot_ids[valid]] = draft_idx[valid]
        return mapping

    def project_aux_hidden(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """Project concatenated target auxiliary hidden states `[B, S, 3*H_target]` -> `[B, S, H]`."""
        x = aux_hidden_states
        if self.input_norm is not None:
            x = self.input_norm(x)
        if self.fc_norm is not None:
            chunks = x.chunk(self.config.num_aux_hidden_states, dim=-1)
            x = torch.cat([norm(c) for norm, c in zip(self.fc_norm, chunks)], dim=-1)
        return self.fc(x)

    def step_forward(
        self,
        embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_prefixes: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        compute_logits: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Execute one autoregressive EAGLE-3 draft step.

        Returns:
            (logits_or_none, next_recurrent_hidden, normed_hidden, new_layer_kvs)
        """
        residual: torch.Tensor | None = None
        h = hidden_states
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            kv_p = kv_prefixes[idx] if kv_prefixes is not None else None
            h, residual, kv = layer(
                embeds=embeds,
                hidden_states=h,
                positions=positions,
                attn_mask=attn_mask,
                kv_prefix=kv_p,
                residual=residual,
            )
            new_kvs.append(kv)

        hidden_prenorm = h + residual if residual is not None else h
        hidden_normed = self.norm(hidden_prenorm)
        next_recurrent = hidden_normed if self.config.norm_output else hidden_prenorm
        logits = self.lm_head(hidden_normed) if compute_logits else None
        return logits, next_recurrent, hidden_normed, new_kvs


class LoRALinear(nn.Module):
    """Drop-in zero-dependency LoRA wrapper with exact `W' = W + (alpha/r) B @ A` merge."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.enabled = True

        device = base_layer.weight.device
        # Keep LoRA adapter parameters in fp32 for clean AdamW precision
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x.to(self.base_layer.weight.dtype))
        if not self.enabled:
            return out
        x_f = self.dropout(x).to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Merge LoRA delta directly into base weight and return a plain `nn.Linear`."""
        merged_w = (
            self.base_layer.weight.detach().to(torch.float32)
            + (self.lora_B.detach().to(torch.float32) @ self.lora_A.detach().to(torch.float32)) * self.scaling
        ).to(self.base_layer.weight.dtype)
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_layer.bias is not None,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        lin.weight.copy_(merged_w)
        if self.base_layer.bias is not None and lin.bias is not None:
            lin.bias.copy_(self.base_layer.bias.detach())
        return lin


def inject_eagle3_lora(
    model: Eagle3DraftModel,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.0,
    target_names: Iterable[str] = DEFAULT_LORA_TARGETS,
    include_lm_head: bool = False,
) -> list[str]:
    """Freeze all base parameters and inject `LoRALinear` into selected linear projections."""
    targets = set(target_names)
    if include_lm_head:
        targets.add("lm_head")

    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: list[str] = []

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and child_name in targets:
                lora_mod = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, child_name, lora_mod)
                wrapped.append(full_name)
            elif not isinstance(child, LoRALinear):
                _recurse(child, full_name)

    _recurse(model)
    return wrapped


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Temporarily toggle LoRA branches on/off (allows zero-VRAM base-drafter KL anchor!)."""
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.enabled = enabled


@torch.no_grad()
def merge_eagle3_lora(model: Eagle3DraftModel) -> int:
    """Fold all `LoRALinear` layers back into plain `nn.Linear` weights in-place."""
    merged_count = 0

    def _recurse(parent: nn.Module) -> None:
        nonlocal merged_count
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.to_merged_linear())
                merged_count += 1
            else:
                _recurse(child)

    _recurse(model)
    return merged_count


def _strip_root_prefix(key: str) -> tuple[str, str]:
    if key.startswith("model."):
        return "model.", key[len("model."):]
    return "", key


def _canonicalize_incoming_key(key: str) -> tuple[str, str, str]:
    """Map checkpoint key to internal `Eagle3DraftModel` key.

    Returns `(internal_key, root_prefix, layer_style_hint)`.
    """
    root_prefix, rest = _strip_root_prefix(key)
    layer_style = ""
    if rest.startswith("midlayer."):
        layer_style = "midlayer"
        internal = "layers.0." + rest[len("midlayer."):]
    elif rest.startswith("layers."):
        layer_style = "layers"
        internal = rest
    elif rest.startswith("aux_norm_low."):
        internal = "fc_norm.0." + rest[len("aux_norm_low."):]
    elif rest.startswith("aux_norm_mid."):
        internal = "fc_norm.1." + rest[len("aux_norm_mid."):]
    elif rest.startswith("aux_norm_high."):
        internal = "fc_norm.2." + rest[len("aux_norm_high."):]
    else:
        internal = rest
    return internal, root_prefix, layer_style


def _internal_to_export_key(internal_key: str, layout: CheckpointKeyLayout) -> str:
    """Map internal `Eagle3DraftModel` state_dict key back to exact source checkpoint key."""
    if internal_key in ("d2t", "t2d", "lm_head.weight", "lm_head.bias"):
        return internal_key
    key = internal_key
    if layout.layer_style == "midlayer" and key.startswith("layers.0."):
        key = "midlayer." + key[len("layers.0."):]
    if layout.root_prefix and not key.startswith(layout.root_prefix):
        key = layout.root_prefix + key
    return key


def _resolve_checkpoint_dir(path_or_repo: str | Path) -> Path:
    p = Path(path_or_repo)
    if p.exists():
        return p
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"Checkpoint path '{path_or_repo}' does not exist locally and `huggingface_hub` is not installed."
        ) from exc
    local_dir = snapshot_download(repo_id=str(path_or_repo))
    return Path(local_dir)


def _load_raw_state_dict(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    sf_single = ckpt_dir / "model.safetensors"
    if sf_single.exists():
        from safetensors.torch import load_file

        return dict(load_file(str(sf_single), device="cpu"))

    sf_shards = sorted(ckpt_dir.glob("*.safetensors"))
    if sf_shards:
        from safetensors.torch import load_file

        merged: dict[str, torch.Tensor] = {}
        for sh in sf_shards:
            merged.update(load_file(str(sh), device="cpu"))
        return merged

    pt_bin = ckpt_dir / "pytorch_model.bin"
    if pt_bin.exists():
        raw = torch.load(str(pt_bin), map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict state_dict in {pt_bin}, got {type(raw).__name__}")
        return dict(raw)

    raise FileNotFoundError(
        f"No model.safetensors, *.safetensors, or pytorch_model.bin found in {ckpt_dir}"
    )


def load_eagle3_checkpoint(
    path_or_repo: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[Eagle3DraftModel, CheckpointKeyLayout]:
    """Load a real EAGLE-3 checkpoint (`safetensors` or `pytorch_model.bin`) and record its exact key layout."""
    ckpt_dir = _resolve_checkpoint_dir(path_or_repo)
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in EAGLE-3 checkpoint directory: {ckpt_dir}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    config = Eagle3DraftConfig.from_dict(raw_cfg)
    raw_sd = _load_raw_state_dict(ckpt_dir)

    if "fc.bias" in raw_sd or "model.fc.bias" in raw_sd:
        config.fc_bias = True

    layer_style = "midlayer"
    root_prefix = ""
    has_embed = False
    has_d2t = False
    has_t2d = False
    internal_sd: dict[str, torch.Tensor] = {}
    tensor_dtypes: dict[str, torch.dtype] = {}
    tensor_shapes: dict[str, tuple[int, ...]] = {}

    for k, v in raw_sd.items():
        tensor_dtypes[k] = v.dtype
        tensor_shapes[k] = tuple(v.shape)
        internal_k, rp, ls = _canonicalize_incoming_key(k)
        if ls:
            layer_style = ls
        if rp and internal_k not in ("d2t", "t2d", "lm_head.weight"):
            root_prefix = rp
        if internal_k == "embed_tokens.weight":
            has_embed = True
        if internal_k == "d2t":
            has_d2t = True
        if internal_k == "t2d":
            has_t2d = True
        internal_sd[internal_k] = v

    layout = CheckpointKeyLayout(
        layer_style=layer_style,
        root_prefix=root_prefix,
        has_embed_tokens=has_embed,
        has_d2t=has_d2t,
        has_t2d=has_t2d,
        tensor_dtypes=tensor_dtypes,
        tensor_shapes=tensor_shapes,
        original_keys=list(raw_sd.keys()),
    )

    model = Eagle3DraftModel(config, include_embed_tokens=has_embed)
    model._has_vocab_mapping = has_d2t or (config.draft_vocab_size != config.vocab_size)

    # Load weights strictly (allowing d2t/t2d to be optional when full-vocab checkpoint omits them)
    missing, unexpected = model.load_state_dict(internal_sd, strict=False)
    allowed_missing = set()
    if not has_d2t:
        allowed_missing.add("d2t")
    if not has_t2d:
        allowed_missing.add("t2d")
    real_missing = [m for m in missing if m not in allowed_missing]
    if real_missing or unexpected:
        raise RuntimeError(
            f"EAGLE-3 checkpoint key mismatch in {ckpt_dir}: missing={real_missing}, unexpected={unexpected}"
        )

    target_dtype = dtype or resolve_torch_dtype(config.torch_dtype)
    # Cast floating-point parameters/buffers while preserving integer/bool d2t/t2d buffers
    for p in model.parameters():
        if p.is_floating_point():
            p.data = p.data.to(device=device, dtype=target_dtype)
        else:
            p.data = p.data.to(device=device)
    for bname, buf in model.named_buffers():
        if bname in ("d2t", "t2d") or not buf.is_floating_point():
            buf.data = buf.data.to(device=device)
        else:
            buf.data = buf.data.to(device=device, dtype=target_dtype)

    return model, layout


@dataclass
class ExportVerificationReport:
    """Round-trip integrity audit produced by `export_native_eagle3`."""

    out_dir: str
    weights_file: str
    config_file: str
    tensor_count: int
    keys_match_source: bool
    shapes_match_source: bool
    dtypes_match_source: bool
    d2t_preserved: bool
    t2d_preserved: bool
    non_finite_tensors: list[str] = field(default_factory=list)
    exported_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def export_native_eagle3(
    model: Eagle3DraftModel,
    out_dir: str | Path,
    layout: CheckpointKeyLayout,
    *,
    merge_lora_in_place: bool = False,
) -> ExportVerificationReport:
    """Merge any LoRA adapters and export a zero-overhead SGLang/vLLM native `model.safetensors` checkpoint.

    Preserves exact source key names (`midlayer.*` vs `layers.0.*`), original tensor dtypes,
    `d2t`/`t2d` vocabulary mapping buffers, and `config.json`.
    """
    from safetensors.torch import load_file, save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Work on a CPU copy if caller does not want in-place merge
    if merge_lora_in_place:
        merge_eagle3_lora(model)
        export_model = model
    else:
        export_model = copy.deepcopy(model).cpu()
        merge_eagle3_lora(export_model)

    state = export_model.state_dict()
    export_tensors: dict[str, torch.Tensor] = {}
    non_finite: list[str] = []

    for internal_k, tensor in state.items():
        if internal_k == "d2t" and not layout.has_d2t:
            continue
        if internal_k == "t2d" and not layout.has_t2d:
            continue
        if internal_k == "embed_tokens.weight" and not layout.has_embed_tokens:
            continue
        if internal_k.endswith(".inv_freq"):
            continue

        ext_k = _internal_to_export_key(internal_k, layout)
        t_cpu = tensor.detach().cpu()
        if ext_k in layout.tensor_dtypes:
            t_cpu = t_cpu.to(layout.tensor_dtypes[ext_k])
        t_cpu = t_cpu.contiguous()

        if t_cpu.is_floating_point() and not torch.isfinite(t_cpu).all():
            non_finite.append(ext_k)
        export_tensors[ext_k] = t_cpu

    if non_finite:
        raise ValueError(f"Refusing to export EAGLE-3 checkpoint with NaN/Inf in tensors: {non_finite}")

    weights_path = out / "model.safetensors"
    save_file(export_tensors, str(weights_path))

    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps(export_model.config.to_export_config(), indent=2) + "\n", encoding="utf-8")

    # Round-trip verify from disk
    reloaded = load_file(str(weights_path), device="cpu")
    src_keys = set(layout.original_keys)
    exp_keys = set(reloaded.keys())
    keys_ok = (not src_keys) or (src_keys == exp_keys)
    shapes_ok = all(
        tuple(reloaded[k].shape) == layout.tensor_shapes[k]
        for k in layout.tensor_shapes
        if k in reloaded
    )
    dtypes_ok = all(
        reloaded[k].dtype == layout.tensor_dtypes[k]
        for k in layout.tensor_dtypes
        if k in reloaded
    )
    d2t_ok = (not layout.has_d2t) or ("d2t" in reloaded and reloaded["d2t"].dtype == torch.int64)
    t2d_ok = (not layout.has_t2d) or ("t2d" in reloaded and reloaded["t2d"].dtype == torch.bool)

    return ExportVerificationReport(
        out_dir=str(out.resolve()),
        weights_file=str(weights_path.resolve()),
        config_file=str(cfg_path.resolve()),
        tensor_count=len(reloaded),
        keys_match_source=keys_ok,
        shapes_match_source=shapes_ok,
        dtypes_match_source=dtypes_ok,
        d2t_preserved=d2t_ok,
        t2d_preserved=t2d_ok,
        non_finite_tensors=non_finite,
        exported_keys=sorted(reloaded.keys()),
    )


def create_synthetic_eagle3_checkpoint(
    out_dir: str | Path,
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    vocab_size: int = 128,
    draft_vocab_size: int = 48,
    target_num_hidden_layers: int = 6,
    dtype: torch.dtype = torch.float32,
    layer_style: str = "midlayer",
    seed: int = 42,
) -> tuple[Path, Eagle3DraftConfig]:
    """Create a tiny synthetic EAGLE-3 checkpoint matching the exact 15-key HF schema for CPU unit tests."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    head_dim = hidden_size // num_attention_heads
    decoder_ids = (1, target_num_hidden_layers // 2 - 1, target_num_hidden_layers - 4) if target_num_hidden_layers >= 6 else (0, target_num_hidden_layers // 2, target_num_hidden_layers - 1)
    dtype_str = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}[dtype]

    raw_cfg = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": hidden_size,
        "initializer_range": 0.02,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": 512,
        "model_type": "llama",
        "num_attention_heads": num_attention_heads,
        "num_hidden_layers": 1,
        "num_key_value_heads": num_key_value_heads,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": dtype_str,
        "vocab_size": vocab_size,
        "draft_vocab_size": draft_vocab_size,
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": list(decoder_ids)},
    }
    (out / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")

    # Select deterministic sorted subset of draft_vocab_size tokens from vocab_size (matching real d2t/t2d)
    perm = torch.randperm(vocab_size, generator=g)[:draft_vocab_size].sort().values
    d2t = (perm - torch.arange(draft_vocab_size, dtype=torch.long)).to(torch.long)
    t2d = torch.zeros(vocab_size, dtype=torch.bool)
    t2d[perm] = True

    lp = "midlayer" if layer_style == "midlayer" else "layers.0"

    def _w(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(dtype)

    tensors = {
        "d2t": d2t,
        "t2d": t2d,
        "fc.weight": _w((hidden_size, 3 * hidden_size)),
        f"{lp}.input_layernorm.weight": torch.ones(hidden_size, dtype=dtype),
        f"{lp}.hidden_norm.weight": torch.ones(hidden_size, dtype=dtype),
        f"{lp}.self_attn.q_proj.weight": _w((num_attention_heads * head_dim, 2 * hidden_size)),
        f"{lp}.self_attn.k_proj.weight": _w((num_key_value_heads * head_dim, 2 * hidden_size)),
        f"{lp}.self_attn.v_proj.weight": _w((num_key_value_heads * head_dim, 2 * hidden_size)),
        f"{lp}.self_attn.o_proj.weight": _w((hidden_size, num_attention_heads * head_dim)),
        f"{lp}.post_attention_layernorm.weight": torch.ones(hidden_size, dtype=dtype),
        f"{lp}.mlp.gate_proj.weight": _w((intermediate_size, hidden_size)),
        f"{lp}.mlp.up_proj.weight": _w((intermediate_size, hidden_size)),
        f"{lp}.mlp.down_proj.weight": _w((hidden_size, intermediate_size)),
        "norm.weight": torch.ones(hidden_size, dtype=dtype),
        "lm_head.weight": _w((draft_vocab_size, hidden_size)),
    }
    save_file(tensors, str(out / "model.safetensors"))
    return out, Eagle3DraftConfig.from_dict(raw_cfg)
