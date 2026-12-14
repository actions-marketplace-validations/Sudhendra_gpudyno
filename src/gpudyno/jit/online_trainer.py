"""Real PyTorch/CUDA `OnlineEAGLE3Adapter` for fast traffic-compiled EAGLE-3 drafting.

Adapts a pre-trained EAGLE-3 checkpoint (`AngelSlim/Qwen3-8B_eagle3`,
`yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`, etc.) to a production traffic distribution
in minutes on 1 GPU using:
  1. Frozen target model auxiliary hidden-state tap (exact SGLang/SpecForge 3-layer hook).
  2. Training-Time Test (TTT) multi-step unrolled forward KL loss (`T = 5..7` steps)
     with exact autoregressive KV-prefix visibility mask.
  3. Both `lora` (zero-VRAM base anchor via LoRA toggle) and `full_draft` adaptation modes.
  4. Base-drafter KL anti-forgetting anchor (`KL(q_base || q_adapted)`) + optional replay buffer.
  5. Automatic measurement of `t2d`/`d2t` domain vocabulary coverage & retained probability mass.
  6. Zero-overhead native `safetensors` merger & round-trip export verification.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eagle3_arch import (
    CheckpointKeyLayout,
    DEFAULT_LORA_TARGETS,
    Eagle3DraftModel,
    ExportVerificationReport,
    export_native_eagle3,
    inject_eagle3_lora,
    load_eagle3_checkpoint,
    resolve_aux_hidden_state_layer_ids,
    resolve_torch_dtype,
    set_lora_enabled,
)
from .schema import TrafficRecord, load_traffic_jsonl, utc_now_iso
from .vocab_remap import VocabRemapReport, remap_eagle3_draft_vocab


@dataclass
class OnlineAdaptConfig:
    """Hyperparameters for `OnlineEAGLE3Adapter`."""

    adapt_mode: str = "lora"  # "lora" | "full_draft"
    lora_rank: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.0
    lora_include_lm_head: bool = False
    lora_targets: tuple[str, ...] = DEFAULT_LORA_TARGETS
    ttt_steps: int = 5
    depth_decay: float = 0.8
    kl_anchor_weight: float = 0.1
    anchor_on_replay_only: bool = False
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 3
    batch_size: int = 2
    grad_accum_steps: int = 4
    max_seq_len: int = 2048
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    target_topk: int = 64
    replay_ratio: float = 0.15
    cache_features_dir: str | None = None
    enable_thinking: bool | None = None
    enable_vocab_remap: bool = True
    max_remap_tokens: int = 2048
    min_oov_freq: int = 2
    norm_match_lm_head: bool = True
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        return d


@dataclass
class PreparedSample:
    """Single pre-extracted target feature sample for fast multi-epoch TTT adaptation."""

    input_ids: torch.Tensor  # [S] int64
    aux_hidden_states: torch.Tensor  # [S, 3 * H_target] bf16/fp16/fp32
    loss_mask: torch.Tensor  # [S] bool (True at pos i if token i+1 is an assistant completion token)
    target_draft_topk_ids: torch.Tensor | None = None  # [S, K] int64 in 0..V_draft-1 (-1 if OOV)
    target_draft_topk_probs: torch.Tensor | None = None  # [S, K] float32 (renormalized over in-vocab top-K)
    target_draft_logits: torch.Tensor | None = None  # optional dense [S, V_draft]
    target_t2d_mass: torch.Tensor | None = None  # [S] float32 retained prob mass inside t2d
    target_next_in_t2d: torch.Tensor | None = None  # [S] bool whether ground-truth next token is in t2d
    is_replay: bool = False


@dataclass
class VocabCoverageStats:
    """Measured coverage of the base checkpoint's `t2d` draft vocabulary on target traffic."""

    supervised_tokens: int
    tokens_in_t2d: int
    t2d_token_coverage: float
    mean_retained_prob_mass: float
    oov_token_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpochMetrics:
    epoch: int
    steps: int
    mean_total_loss: float
    mean_ttt_kl: float
    mean_anchor_kl: float
    depth_kl: list[float]
    depth_top1_acc: list[float]
    expected_accept_len_proxy: float
    wall_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdaptRunReport:
    """Structured receipt emitted by `OnlineEAGLE3Adapter`."""

    status: str
    created_utc: str
    adapt_mode: str
    device: str
    trainable_params: int
    total_params: int
    num_train_samples: int
    num_replay_samples: int
    total_wall_s: float
    config: dict[str, Any]
    vocab_coverage: dict[str, Any]
    epoch_metrics: list[dict[str, Any]]
    export_report: dict[str, Any] | None = None
    vocab_remap_report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_decoder_layers(target_model: nn.Module) -> nn.ModuleList | None:
    """Locate standard HF CausalLM decoder layer ModuleList (e.g. `model.model.layers`)."""
    inner = getattr(target_model, "model", None)
    if inner is not None and isinstance(getattr(inner, "layers", None), nn.ModuleList):
        return inner.layers
    if isinstance(getattr(target_model, "layers", None), nn.ModuleList):
        return target_model.layers
    return None


def project_target_logits_to_draft_topk(
    target_logits: torch.Tensor,
    target_to_draft_idx: torch.Tensor,
    topk: int = 64,
    next_token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress full-vocab target logits `[S, V_target]` into sparse top-K draft-vocab probabilities.

    Returns:
        (draft_topk_ids [S, K], draft_topk_probs [S, K], retained_mass [S], next_in_t2d [S])
    """
    seq_len, vocab_size = target_logits.shape
    k = min(int(topk), vocab_size)
    logits_f = target_logits.to(torch.float32)
    log_z = torch.logsumexp(logits_f, dim=-1, keepdim=True)  # [S, 1]
    top_vals, top_target_ids = torch.topk(logits_f, k=k, dim=-1)  # [S, K]
    top_probs = (top_vals - log_z).exp()  # exact full-vocab probabilities for top-K tokens

    draft_ids = target_to_draft_idx[top_target_ids]  # [S, K], -1 for OOV
    in_vocab = draft_ids >= 0
    kept_probs = torch.where(in_vocab, top_probs, torch.zeros_like(top_probs))
    retained_mass = kept_probs.sum(dim=-1)  # [S]
    denom = retained_mass.unsqueeze(-1).clamp_min(1e-12)
    norm_probs = torch.where(in_vocab, kept_probs / denom, torch.zeros_like(kept_probs))

    if next_token_ids is not None:
        safe_next = next_token_ids.clamp(min=0, max=vocab_size - 1)
        next_in_t2d = target_to_draft_idx[safe_next] >= 0
    else:
        next_in_t2d = in_vocab[:, 0]

    return draft_ids.to(torch.int64), norm_probs.to(torch.float32), retained_mass.to(torch.float32), next_in_t2d


class FrozenTargetTap:
    """Extracts 3-layer auxiliary hidden states and sparse top-K target distributions with zero grad."""

    def __init__(
        self,
        target_model: nn.Module,
        decoder_layer_ids: tuple[int, ...],
        target_to_draft_idx: torch.Tensor,
        *,
        topk: int = 64,
        device: str | torch.device = "cpu",
    ) -> None:
        self.target_model = target_model
        self.target_model.eval()
        for p in self.target_model.parameters():
            p.requires_grad_(False)
        self.decoder_layer_ids = tuple(decoder_layer_ids)
        self.hf_indices = tuple(lid + 1 for lid in self.decoder_layer_ids)
        self.target_to_draft_idx = target_to_draft_idx.to(device)
        self.topk = int(topk)
        self.device = torch.device(device)
        self._layers = _find_decoder_layers(self.target_model)

    def get_embed_tokens(self) -> nn.Module:
        if hasattr(self.target_model, "get_input_embeddings"):
            emb = self.target_model.get_input_embeddings()
            if emb is not None:
                return emb
        inner = getattr(self.target_model, "model", self.target_model)
        emb = getattr(inner, "embed_tokens", None)
        if emb is None:
            raise AttributeError("Could not locate `embed_tokens` on target_model.")
        return emb

    @torch.no_grad()
    def extract_sample(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        is_replay: bool = False,
        store_dtype: torch.dtype = torch.bfloat16,
    ) -> PreparedSample:
        """Run one frozen target forward pass and return CPU-resident `PreparedSample`."""
        ids_1d = input_ids.detach().to(torch.long).view(-1)
        mask_1d = loss_mask.detach().to(torch.bool).view(-1)
        ids_dev = ids_1d.unsqueeze(0).to(self.device)  # [1, S]

        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        if self._layers is not None:
            def _make_hook(lid: int) -> Callable[..., None]:
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    captured[lid] = h.detach()
                return _hook

            for lid in self.decoder_layer_ids:
                handles.append(self._layers[lid].register_forward_hook(_make_hook(lid)))
            try:
                out = self.target_model(input_ids=ids_dev, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            aux_list = [captured[lid][0] for lid in self.decoder_layer_ids]
        else:
            out = self.target_model(input_ids=ids_dev, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            aux_list = [hs[idx][0].detach() for idx in self.hf_indices]

        aux_cat = torch.cat(aux_list, dim=-1)  # [S, 3*H_target]
        logits = out.logits[0].detach()  # [S, V_target]

        next_ids = torch.zeros_like(ids_dev[0])
        if ids_dev.shape[1] > 1:
            next_ids[:-1] = ids_dev[0, 1:]
        draft_ids, draft_probs, retained_mass, next_in_t2d = project_target_logits_to_draft_topk(
            logits,
            self.target_to_draft_idx,
            topk=self.topk,
            next_token_ids=next_ids,
        )

        return PreparedSample(
            input_ids=ids_1d.cpu(),
            aux_hidden_states=aux_cat.to(dtype=store_dtype).cpu(),
            loss_mask=mask_1d.cpu(),
            target_draft_topk_ids=draft_ids.cpu(),
            target_draft_topk_probs=draft_probs.cpu(),
            target_t2d_mass=retained_mass.cpu(),
            target_next_in_t2d=next_in_t2d.cpu(),
            is_replay=is_replay,
        )


def compute_vocab_coverage(samples: Sequence[PreparedSample]) -> VocabCoverageStats:
    """Measure how much of the supervised traffic falls inside the draft model's `t2d` vocabulary."""
    total_toks = 0
    in_t2d = 0
    mass_sum = 0.0
    mass_cnt = 0

    for s in samples:
        if s.is_replay:
            continue
        m = s.loss_mask.bool()
        n = int(m.sum().item())
        if n == 0:
            continue
        total_toks += n
        if s.target_next_in_t2d is not None:
            in_t2d += int(s.target_next_in_t2d[m].sum().item())
        else:
            in_t2d += n
        if s.target_t2d_mass is not None:
            mass_sum += float(s.target_t2d_mass[m].sum().item())
            mass_cnt += n

    if total_toks == 0:
        return VocabCoverageStats(0, 0, 1.0, 1.0, 0.0)
    cov = in_t2d / total_toks
    mean_mass = (mass_sum / mass_cnt) if mass_cnt > 0 else 1.0
    return VocabCoverageStats(
        supervised_tokens=total_toks,
        tokens_in_t2d=in_t2d,
        t2d_token_coverage=round(cov, 6),
        mean_retained_prob_mass=round(mean_mass, 6),
        oov_token_rate=round(1.0 - cov, 6),
    )


def _collate_prepared_batch(
    batch: Sequence[PreparedSample],
    device: torch.device,
    model_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_s = max(int(s.input_ids.shape[0]) for s in batch)
    aux_dim = int(batch[0].aux_hidden_states.shape[-1])

    input_ids = torch.zeros((bsz, max_s), dtype=torch.long)
    aux_hidden = torch.zeros((bsz, max_s, aux_dim), dtype=model_dtype)
    loss_mask = torch.zeros((bsz, max_s), dtype=torch.bool)
    attn_mask = torch.zeros((bsz, max_s), dtype=torch.bool)
    is_replay = torch.zeros((bsz,), dtype=torch.bool)

    use_dense = batch[0].target_draft_logits is not None
    draft_logits: torch.Tensor | None = None
    topk_ids: torch.Tensor | None = None
    topk_probs: torch.Tensor | None = None

    if use_dense:
        v_draft = int(batch[0].target_draft_logits.shape[-1])  # type: ignore[union-attr]
        draft_logits = torch.zeros((bsz, max_s, v_draft), dtype=torch.float32)
    else:
        assert batch[0].target_draft_topk_ids is not None and batch[0].target_draft_topk_probs is not None
        k = int(batch[0].target_draft_topk_ids.shape[-1])
        topk_ids = torch.full((bsz, max_s, k), -1, dtype=torch.long)
        topk_probs = torch.zeros((bsz, max_s, k), dtype=torch.float32)

    for i, s in enumerate(batch):
        sl = int(s.input_ids.shape[0])
        input_ids[i, :sl] = s.input_ids
        aux_hidden[i, :sl] = s.aux_hidden_states.to(model_dtype)
        loss_mask[i, :sl] = s.loss_mask
        attn_mask[i, :sl] = True
        is_replay[i] = bool(s.is_replay)
        if use_dense and draft_logits is not None and s.target_draft_logits is not None:
            draft_logits[i, :sl] = s.target_draft_logits.to(torch.float32)
        elif topk_ids is not None and topk_probs is not None:
            assert s.target_draft_topk_ids is not None and s.target_draft_topk_probs is not None
            topk_ids[i, :sl] = s.target_draft_topk_ids
            topk_probs[i, :sl] = s.target_draft_topk_probs

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids.to(device),
        "aux_hidden_states": aux_hidden.to(device),
        "loss_mask": loss_mask.to(device),
        "attention_mask": attn_mask.to(device),
        "is_replay": is_replay.to(device),
    }
    if draft_logits is not None:
        out["target_draft_logits"] = draft_logits.to(device)
    if topk_ids is not None and topk_probs is not None:
        out["target_draft_topk_ids"] = topk_ids.to(device)
        out["target_draft_topk_probs"] = topk_probs.to(device)
    return out


def _build_ttt_visibility_mask(
    attention_mask: torch.Tensor,
    depth: int,
) -> torch.Tensor:
    """Exact SpecForge EAGLE-3 TTT attention visibility mask `[B, 1, S, (depth + 1) * S]`.

    At rollout `depth`, query anchor `i` attends to:
      - all depth-0 prefix keys `j <= i` (valid non-pad tokens), AND
      - its own autoregressive chain `depth = 1..depth` at `j == i`.
    Padded query positions attend to their own current-depth slot so SDPA never sees all-False rows.
    """
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    anchor = torch.arange(seq_len, device=device)
    all_anchor = anchor.repeat(depth + 1)  # [(d+1)*S]
    all_depth = torch.arange(depth + 1, device=device).repeat_interleave(seq_len)  # [(d+1)*S]

    base_vis = ((all_depth[None, :] == 0) & (anchor[:, None] >= all_anchor[None, :])) | (
        anchor[:, None] == all_anchor[None, :]
    )  # [S, (d+1)*S]
    key_valid = attention_mask.repeat(1, depth + 1)  # [B, (d+1)*S]
    vis = base_vis.unsqueeze(0) & key_valid.unsqueeze(1)  # [B, S, (d+1)*S]

    self_current = (all_depth[None, :] == depth) & (anchor[:, None] == all_anchor[None, :])
    vis = vis | self_current.unsqueeze(0)
    return vis.unsqueeze(1)


def _forward_kl_from_sparse_topk(
    draft_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked forward KL `KL(p_target || q_draft)` and top-1 agreement count."""
    log_q = F.log_softmax(draft_logits.to(torch.float32), dim=-1)  # [B, S, V_d]
    safe_ids = topk_ids.clamp(min=0)
    gathered_log_q = log_q.gather(dim=-1, index=safe_ids)  # [B, S, K]
    valid_k = (topk_ids >= 0) & (topk_probs > 0)
    p = torch.where(valid_k, topk_probs.to(torch.float32), torch.zeros_like(topk_probs, dtype=torch.float32))
    log_p = torch.where(valid_k, p.clamp_min(1e-12).log(), torch.zeros_like(p))

    kl_pos = (p * (log_p - gathered_log_q)).sum(dim=-1).clamp_min(0.0)  # [B, S]
    has_mass = p.sum(dim=-1) > 0.5
    eff_mask = mask & has_mass

    denom = eff_mask.to(torch.float32).sum()
    if denom.item() == 0:
        zero = draft_logits.sum() * 0.0
        return zero, zero.detach(), denom.detach()

    mean_kl = (kl_pos * eff_mask.to(torch.float32)).sum() / denom
    pred_top1 = draft_logits.argmax(dim=-1)
    target_top1 = topk_ids[..., 0]
    correct = ((pred_top1 == target_top1) & eff_mask).to(torch.float32).sum().detach()
    return mean_kl, correct, denom.detach()


def _forward_kl_from_dense_logits(
    draft_logits: torch.Tensor,
    target_draft_logits: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked forward KL `KL(softmax(target) || softmax(draft))` from dense draft-vocab logits."""
    log_q = F.log_softmax(draft_logits.to(torch.float32), dim=-1)
    log_p = F.log_softmax(target_draft_logits.to(torch.float32), dim=-1)
    p = log_p.exp()
    kl_pos = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)

    denom = mask.to(torch.float32).sum()
    if denom.item() == 0:
        zero = draft_logits.sum() * 0.0
        return zero, zero.detach(), denom.detach()

    mean_kl = (kl_pos * mask.to(torch.float32)).sum() / denom
    correct = ((draft_logits.argmax(dim=-1) == target_draft_logits.argmax(dim=-1)) & mask).to(torch.float32).sum().detach()
    return mean_kl, correct, denom.detach()


def _unroll_ttt_logits(
    draft_model: Eagle3DraftModel,
    embeds_all: torch.Tensor,
    aux_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    ttt_steps: int,
) -> list[torch.Tensor]:
    """Run differentiable `T`-step TTT rollout and return draft logits `[B, S, V_draft]` for each depth."""
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    anchor = torch.arange(seq_len, device=device)

    hidden = draft_model.project_aux_hidden(aux_hidden_states)
    kv_prefixes: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(draft_model.layers)
    logits_per_depth: list[torch.Tensor] = []

    for depth in range(ttt_steps):
        target_pos = anchor + depth + 1
        safe_pos = target_pos.clamp(max=seq_len - 1)
        step_embeds = embeds_all[:, safe_pos, :]  # [B, S, H]
        step_positions = (anchor + depth).unsqueeze(0).expand(bsz, -1)
        vis_mask = _build_ttt_visibility_mask(attention_mask, depth)

        logits, next_hidden, _, new_kvs = draft_model.step_forward(
            embeds=step_embeds,
            hidden_states=hidden,
            positions=step_positions,
            attn_mask=vis_mask,
            kv_prefixes=kv_prefixes,
            compute_logits=True,
        )
        assert logits is not None
        logits_per_depth.append(logits)

        # Append differentiable K/V to prefix for subsequent TTT depths
        updated_prefixes: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for idx, (k_new, v_new) in enumerate(new_kvs):
            prev = kv_prefixes[idx]
            if prev is None:
                updated_prefixes.append((k_new, v_new))
            else:
                updated_prefixes.append((torch.cat([prev[0], k_new], dim=2), torch.cat([prev[1], v_new], dim=2)))
        kv_prefixes = updated_prefixes
        hidden = next_hidden

    return logits_per_depth


def compute_ttt_batch_loss(
    draft_model: Eagle3DraftModel,
    embed_tokens: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    ttt_steps: int = 5,
    depth_decay: float = 0.8,
    kl_anchor_weight: float = 0.1,
    anchor_on_replay_only: bool = False,
    base_draft_model: Eagle3DraftModel | None = None,
    use_lora_toggle_anchor: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute T-step TTT forward KL loss + optional base-drafter KL anti-forgetting anchor."""
    input_ids = batch["input_ids"]
    aux_hidden = batch["aux_hidden_states"]
    loss_mask = batch["loss_mask"]
    attention_mask = batch["attention_mask"]
    is_replay = batch["is_replay"]

    bsz, seq_len = input_ids.shape
    device = input_ids.device
    anchor = torch.arange(seq_len, device=device)

    with torch.no_grad():
        embeds_all = embed_tokens(input_ids).to(aux_hidden.dtype).detach()

    # Optional base-drafter reference logits for anti-forgetting anchor
    base_logits_list: list[torch.Tensor] | None = None
    if kl_anchor_weight > 0.0:
        if use_lora_toggle_anchor:
            set_lora_enabled(draft_model, False)
            with torch.no_grad():
                base_logits_list = _unroll_ttt_logits(draft_model, embeds_all, aux_hidden, attention_mask, ttt_steps)
            set_lora_enabled(draft_model, True)
        elif base_draft_model is not None:
            base_dtype = base_draft_model.norm.weight.dtype
            with torch.no_grad():
                base_logits_list = _unroll_ttt_logits(
                    base_draft_model,
                    embeds_all.to(base_dtype),
                    aux_hidden.to(base_dtype),
                    attention_mask,
                    ttt_steps,
                )

    adapt_logits_list = _unroll_ttt_logits(draft_model, embeds_all, aux_hidden, attention_mask, ttt_steps)

    weights = [depth_decay ** d for d in range(ttt_steps)]
    weight_sum = sum(weights)
    norm_weights = [w / weight_sum for w in weights]

    total_ttt_kl = torch.zeros((), dtype=torch.float32, device=device)
    total_anchor_kl = torch.zeros((), dtype=torch.float32, device=device)
    depth_kls: list[float] = []
    depth_accs: list[float] = []

    use_dense = "target_draft_logits" in batch
    has_replay_in_batch = bool(is_replay.any().item())

    for d in range(ttt_steps):
        target_pos = anchor + d + 1
        valid_pos = target_pos < seq_len
        safe_pos = target_pos.clamp(max=seq_len - 1)
        step_mask = loss_mask[:, safe_pos] & attention_mask[:, safe_pos] & valid_pos.unsqueeze(0)

        logits_d = adapt_logits_list[d]
        if use_dense:
            target_d = batch["target_draft_logits"][:, safe_pos, :]
            kl_d, correct_d, count_d = _forward_kl_from_dense_logits(logits_d, target_d, step_mask)
        else:
            ids_d = batch["target_draft_topk_ids"][:, safe_pos, :]
            probs_d = batch["target_draft_topk_probs"][:, safe_pos, :]
            kl_d, correct_d, count_d = _forward_kl_from_sparse_topk(logits_d, ids_d, probs_d, step_mask)

        total_ttt_kl = total_ttt_kl + norm_weights[d] * kl_d
        depth_kls.append(float(kl_d.detach().item()))
        acc_d = float((correct_d / count_d.clamp_min(1.0)).item()) if count_d.item() > 0 else 0.0
        depth_accs.append(acc_d)

        if base_logits_list is not None and kl_anchor_weight > 0.0:
            if anchor_on_replay_only and has_replay_in_batch:
                anchor_mask = step_mask & is_replay.unsqueeze(1)
            elif anchor_on_replay_only and not has_replay_in_batch:
                anchor_mask = torch.zeros_like(step_mask)
            else:
                anchor_mask = step_mask
            if anchor_mask.any():
                log_q_base = F.log_softmax(base_logits_list[d].to(torch.float32), dim=-1)
                q_base = log_q_base.exp()
                log_q_adapt = F.log_softmax(logits_d.to(torch.float32), dim=-1)
                akl_pos = (q_base * (log_q_base - log_q_adapt)).sum(dim=-1).clamp_min(0.0)
                akl_d = (akl_pos * anchor_mask.to(torch.float32)).sum() / anchor_mask.to(torch.float32).sum().clamp_min(1.0)
                total_anchor_kl = total_anchor_kl + norm_weights[d] * akl_d

    total_loss = total_ttt_kl + kl_anchor_weight * total_anchor_kl

    # Expected acceptance length proxy: 1 + sum_{d=0}^{T-1} prod_{j=0}^{d} acc_j
    exp_accept = 1.0
    cum_p = 1.0
    for a in depth_accs:
        cum_p *= a
        exp_accept += cum_p

    stats = {
        "total_loss": float(total_loss.detach().item()),
        "ttt_kl": float(total_ttt_kl.detach().item()),
        "anchor_kl": float(total_anchor_kl.detach().item()),
        "depth_kl": depth_kls,
        "depth_top1_acc": depth_accs,
        "expected_accept_len_proxy": round(exp_accept, 4),
    }
    return total_loss, stats


def tokenize_traffic_record(
    rec: TrafficRecord,
    tokenizer: Any,
    max_seq_len: int = 2048,
    enable_thinking: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Format a `TrafficRecord` with the exact target chat template and build an assistant-only loss mask."""
    prompt_msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in rec.messages]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": rec.completion_text}]

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        ct_kwargs: dict[str, Any] = {}
        if enable_thinking is not None:
            ct_kwargs["enable_thinking"] = enable_thinking
        prompt_ids = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=True,
            add_generation_prompt=True,
            **ct_kwargs,
        )
        full_ids = tokenizer.apply_chat_template(
            full_msgs,
            tokenize=True,
            add_generation_prompt=False,
            **ct_kwargs,
        )
        # Handle transformers >=4.49 / 5.x returning BatchEncoding (UserDict / Mapping)
        if isinstance(prompt_ids, Mapping) or hasattr(prompt_ids, "input_ids"):
            prompt_ids = prompt_ids["input_ids"]
        if isinstance(full_ids, Mapping) or hasattr(full_ids, "input_ids"):
            full_ids = full_ids["input_ids"]
        # Unwrap accidental batch dim [[...]] if present
        if prompt_ids and isinstance(prompt_ids[0], (list, tuple)):
            prompt_ids = prompt_ids[0]
        if full_ids and isinstance(full_ids[0], (list, tuple)):
            full_ids = full_ids[0]
        prompt_ids = list(prompt_ids)
        full_ids = list(full_ids)
        # Guard against template prefix mismatch (e.g. Qwen3 <think> auto-insertion)
        if full_ids[: len(prompt_ids)] != prompt_ids:
            comp_ids = list(tokenizer.encode(rec.completion_text, add_special_tokens=False))
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos_id, int):
                comp_ids.append(eos_id)
            full_ids = prompt_ids + comp_ids
    else:
        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs) + "\nassistant: "
        full_text = prompt_text + rec.completion_text
        prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=True))
        full_ids = list(tokenizer.encode(full_text, add_special_tokens=True))

    full_ids = full_ids[:max_seq_len]
    prompt_len = len(prompt_ids)
    seq_len = len(full_ids)
    if seq_len < 4 or prompt_len >= seq_len - 2:
        return None

    loss_mask = torch.zeros(seq_len, dtype=torch.bool)
    # Position i predicts token i+1; supervise only when token i+1 is inside the assistant completion
    start_pos = max(0, prompt_len - 1)
    loss_mask[start_pos : seq_len - 1] = True
    return torch.tensor(full_ids, dtype=torch.long), loss_mask


class OnlineEAGLE3Adapter:
    """End-to-end online traffic-compiled EAGLE-3 trainer and zero-overhead exporter."""

    def __init__(
        self,
        draft_model: Eagle3DraftModel,
        layout: CheckpointKeyLayout,
        embed_tokens: nn.Module,
        config: OnlineAdaptConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.draft_model = draft_model
        self.layout = layout
        self.embed_tokens = embed_tokens
        self.config = config or OnlineAdaptConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.draft_model.to(self.device)
        self.embed_tokens.to(self.device)
        self.embed_tokens.eval()
        for p in self.embed_tokens.parameters():
            p.requires_grad_(False)

        self.base_draft_model: Eagle3DraftModel | None = None
        self.lora_wrapped_modules: list[str] = []
        self._configured = False

    def _prepare_trainable_parameters(self) -> tuple[int, int]:
        if self._configured:
            trainable = sum(p.numel() for p in self.draft_model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.draft_model.parameters())
            return trainable, total

        mode = self.config.adapt_mode.lower().strip()
        if mode == "lora":
            self.lora_wrapped_modules = inject_eagle3_lora(
                self.draft_model,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
                dropout=self.config.lora_dropout,
                target_names=self.config.lora_targets,
                include_lm_head=self.config.lora_include_lm_head,
            )
            self.draft_model.to(self.device)
        elif mode == "full_draft":
            if self.config.kl_anchor_weight > 0.0:
                self.base_draft_model = copy.deepcopy(self.draft_model).to(self.device)
                self.base_draft_model.eval()
                for p in self.base_draft_model.parameters():
                    p.requires_grad_(False)
            # Keep trainable full-draft weights in fp32 master precision to prevent
            # bf16 mantissa underflow at small learning rates (e.g. 1e-5..5e-5);
            # export_native_eagle3 casts weights back to exact source bf16/fp16 dtypes.
            for name, p in self.draft_model.named_parameters():
                if name.startswith("embed_tokens"):
                    p.requires_grad_(False)
                else:
                    if p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(torch.float32)
                    p.requires_grad_(True)
        else:
            raise ValueError(f"Unsupported adapt_mode '{self.config.adapt_mode}'. Use 'lora' or 'full_draft'.")

        self._configured = True
        trainable = sum(p.numel() for p in self.draft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.draft_model.parameters())
        return trainable, total

    def fit_prepared(
        self,
        samples: Sequence[PreparedSample],
        *,
        out_dir: str | Path | None = None,
        progress_cb: Callable[[EpochMetrics], None] | None = None,
        vocab_remap_report: dict[str, Any] | None = None,
    ) -> AdaptRunReport:
        """Train on pre-extracted `PreparedSample`s (CPU unit-testable and GPU cached-feature ready)."""
        if not samples:
            raise ValueError("Cannot run OnlineEAGLE3Adapter on empty sample list.")

        t0 = time.perf_counter()
        rng = random.Random(self.config.seed)
        torch.manual_seed(self.config.seed)

        trainable_params, total_params = self._prepare_trainable_parameters()
        vocab_stats = compute_vocab_coverage(samples)

        model_dtype = self.draft_model.norm.weight.dtype
        opt_params = [p for p in self.draft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            opt_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
        )

        bs = max(1, int(self.config.batch_size))
        accum = max(1, int(self.config.grad_accum_steps))
        steps_per_epoch = max(1, math.ceil(len(samples) / bs))
        total_opt_steps = max(1, math.ceil((steps_per_epoch * self.config.epochs) / accum))
        warmup_steps = int(total_opt_steps * self.config.warmup_ratio)

        def _lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        use_lora_anchor = self.config.adapt_mode.lower().strip() == "lora"
        # Use BF16 autocast on CUDA for both LoRA (bf16 base) and full_draft (fp32 master weights)
        amp_dtype = model_dtype if model_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        use_cuda_amp = self.device.type == "cuda" and (
            model_dtype in (torch.bfloat16, torch.float16) or self.config.adapt_mode.lower().strip() == "full_draft"
        )

        epoch_reports: list[EpochMetrics] = []
        indices = list(range(len(samples)))

        self.draft_model.train()
        for ep in range(1, self.config.epochs + 1):
            ep_t0 = time.perf_counter()
            rng.shuffle(indices)
            optimizer.zero_grad(set_to_none=True)

            tot_loss_sum = 0.0
            ttt_kl_sum = 0.0
            anchor_kl_sum = 0.0
            depth_kl_sums = [0.0] * self.config.ttt_steps
            depth_acc_sums = [0.0] * self.config.ttt_steps
            exp_acc_sum = 0.0
            micro_steps = 0

            for b_idx in range(0, len(indices), bs):
                batch_samples = [samples[j] for j in indices[b_idx : b_idx + bs]]
                batch = _collate_prepared_batch(batch_samples, self.device, model_dtype)

                if use_cuda_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        loss, st = compute_ttt_batch_loss(
                            self.draft_model,
                            self.embed_tokens,
                            batch,
                            ttt_steps=self.config.ttt_steps,
                            depth_decay=self.config.depth_decay,
                            kl_anchor_weight=self.config.kl_anchor_weight,
                            anchor_on_replay_only=self.config.anchor_on_replay_only,
                            base_draft_model=self.base_draft_model,
                            use_lora_toggle_anchor=use_lora_anchor,
                        )
                else:
                    loss, st = compute_ttt_batch_loss(
                        self.draft_model,
                        self.embed_tokens,
                        batch,
                        ttt_steps=self.config.ttt_steps,
                        depth_decay=self.config.depth_decay,
                        kl_anchor_weight=self.config.kl_anchor_weight,
                        anchor_on_replay_only=self.config.anchor_on_replay_only,
                        base_draft_model=self.base_draft_model,
                        use_lora_toggle_anchor=use_lora_anchor,
                    )

                scaled_loss = loss / float(accum)
                scaled_loss.backward()

                micro_steps += 1
                tot_loss_sum += st["total_loss"]
                ttt_kl_sum += st["ttt_kl"]
                anchor_kl_sum += st["anchor_kl"]
                exp_acc_sum += st["expected_accept_len_proxy"]
                for d in range(self.config.ttt_steps):
                    depth_kl_sums[d] += st["depth_kl"][d]
                    depth_acc_sums[d] += st["depth_top1_acc"][d]

                is_last = (b_idx + bs) >= len(indices)
                if (micro_steps % accum == 0) or is_last:
                    if self.config.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(opt_params, self.config.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            n_ms = max(1, micro_steps)
            em = EpochMetrics(
                epoch=ep,
                steps=micro_steps,
                mean_total_loss=round(tot_loss_sum / n_ms, 6),
                mean_ttt_kl=round(ttt_kl_sum / n_ms, 6),
                mean_anchor_kl=round(anchor_kl_sum / n_ms, 6),
                depth_kl=[round(x / n_ms, 6) for x in depth_kl_sums],
                depth_top1_acc=[round(x / n_ms, 6) for x in depth_acc_sums],
                expected_accept_len_proxy=round(exp_acc_sum / n_ms, 4),
                wall_s=round(time.perf_counter() - ep_t0, 3),
            )
            epoch_reports.append(em)
            if progress_cb is not None:
                progress_cb(em)

        self.draft_model.eval()
        export_rep: ExportVerificationReport | None = None
        if out_dir is not None:
            export_rep = export_native_eagle3(self.draft_model, out_dir, self.layout, merge_lora_in_place=False)

        num_replay = sum(1 for s in samples if s.is_replay)
        report = AdaptRunReport(
            status="ADAPTED_OK",
            created_utc=utc_now_iso(),
            adapt_mode=self.config.adapt_mode,
            device=str(self.device),
            trainable_params=trainable_params,
            total_params=total_params,
            num_train_samples=len(samples) - num_replay,
            num_replay_samples=num_replay,
            total_wall_s=round(time.perf_counter() - t0, 3),
            config=self.config.to_dict(),
            vocab_coverage=vocab_stats.to_dict(),
            epoch_metrics=[e.to_dict() for e in epoch_reports],
            export_report=export_rep.to_dict() if export_rep is not None else None,
            vocab_remap_report=vocab_remap_report,
        )
        if out_dir is not None:
            (Path(out_dir) / "adapt_receipt.json").write_text(
                json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
        return report


class FP8ChannelLinear(nn.Module):
    """Memory-efficient on-the-fly FP8 linear layer keeping weights in `float8_e4m3fn` (~1 byte/param).

    Supports per-channel (`[out, 1]` or `[out]`), per-tensor scalar (`[1]`), and 2D blockwise
    (`[out // b_out, in // b_in]`) FP8 scale factors (`weight_scale` / `weight_scale_inv`), plus
    optional bias (for Qwen2/Qwen2.5 attention projections). Avoids decompressing 70B FP8 models
    into 141 GB BF16 on GPU.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=compute_dtype))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=compute_dtype))
        else:
            self.bias = None

    def _expand_scale(self, dtype: torch.dtype) -> torch.Tensor:
        scale = self.weight_scale.to(dtype)
        if scale.ndim == 0 or scale.numel() == 1:
            return scale
        if scale.ndim == 1 and scale.shape[0] == self.out_features:
            return scale.unsqueeze(-1)
        if scale.ndim == 2:
            s_out, s_in = scale.shape
            if s_out == self.out_features and s_in == 1:
                return scale
            if s_out > 0 and s_in > 0 and (self.out_features % s_out == 0) and (self.in_features % s_in == 0):
                rep_out = self.out_features // s_out
                rep_in = self.in_features // s_in
                return scale.repeat_interleave(rep_out, dim=0).repeat_interleave(rep_in, dim=1)
        return scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) * self._expand_scale(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _list_safetensors_shards(model_dir: Path) -> list[Path]:
    index_p = model_dir / "model.safetensors.index.json"
    if index_p.exists():
        wm = json.loads(index_p.read_text(encoding="utf-8")).get("weight_map") or {}
        shards = sorted({model_dir / fname for fname in wm.values() if str(fname).endswith(".safetensors")})
        if shards:
            return shards
    return sorted(model_dir.glob("*.safetensors"))


def inspect_fp8_safetensors_layers(model_dir: str | Path) -> tuple[set[str], dict[str, str]]:
    """Inspect safetensors headers (0 weight bytes loaded) for `float8_e4m3fn` linear layers & scale keys.

    Returns:
        `(fp8_module_names, scale_key_to_canonical)` where `fp8_module_names` are module paths
        like `"model.layers.0.self_attn.q_proj"` whose `.weight` is `F8_E4M3` and has a companion
        `.weight_scale` or `.weight_scale_inv` tensor.
    """
    from safetensors import safe_open

    mdir = Path(model_dir)
    if not mdir.is_dir():
        return set(), {}

    shards = _list_safetensors_shards(mdir)
    if not shards:
        return set(), {}

    fp8_weight_modules: set[str] = set()
    scale_keys: dict[str, str] = {}
    for sp in shards:
        if not sp.exists():
            continue
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".weight"):
                    sl = f.get_slice(k)
                    if str(sl.get_dtype()).upper() in ("F8_E4M3", "FLOAT8_E4M3FN"):
                        fp8_weight_modules.add(k[: -len(".weight")])
                elif k.endswith(".weight_scale"):
                    mod_name = k[: -len(".weight_scale")]
                    scale_keys[k] = f"{mod_name}.weight_scale"
                elif k.endswith(".weight_scale_inv"):
                    mod_name = k[: -len(".weight_scale_inv")]
                    scale_keys[k] = f"{mod_name}.weight_scale"

    matched_modules = {
        m for m in fp8_weight_modules if (f"{m}.weight_scale" in scale_keys or f"{m}.weight_scale_inv" in scale_keys)
    }
    return matched_modules, scale_keys


def load_fp8_causal_lm_zero_oom(
    model_path: str | Path,
    *,
    device: str | torch.device = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Load any Llama/Qwen-style FP8 safetensors CausalLM without decompressing weights to BF16.

    Replaces every `nn.Linear` whose checkpoint `.weight` is `float8_e4m3fn` with
    `FP8ChannelLinear` (~1 byte/param + scale) and streams safetensors shards directly onto
    `device` with `assign=True`. Keeps a 70B FP8 model at ~68-72 GB instead of 141 GB BF16.
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM

    mdir = Path(model_path)
    if not mdir.is_dir():
        from huggingface_hub import snapshot_download

        mdir = Path(snapshot_download(str(model_path)))

    fp8_modules, scale_key_map = inspect_fp8_safetensors_layers(mdir)
    if not fp8_modules:
        raise ValueError(f"Checkpoint at {mdir} does not contain float8_e4m3fn linear weights + scales.")

    dev = torch.device(device)
    dev_str = str(dev)
    t_cfg = AutoConfig.from_pretrained(str(mdir), trust_remote_code=True)
    if hasattr(t_cfg, "quantization_config"):
        delattr(t_cfg, "quantization_config")

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(t_cfg, dtype=compute_dtype, trust_remote_code=True)

    # Replace only the exact Linear modules whose checkpoint tensors are FP8 (works for Llama, Qwen, Mistral, etc.)
    replaced = 0
    for mod_name in sorted(fp8_modules):
        parts = mod_name.split(".")
        parent: nn.Module = model
        found = True
        for attr in parts[:-1]:
            if not hasattr(parent, attr):
                found = False
                break
            parent = getattr(parent, attr)
        if not found or not hasattr(parent, parts[-1]):
            continue
        orig = getattr(parent, parts[-1])
        if isinstance(orig, nn.Linear):
            setattr(
                parent,
                parts[-1],
                FP8ChannelLinear(
                    orig.in_features,
                    orig.out_features,
                    has_bias=orig.bias is not None,
                    compute_dtype=compute_dtype,
                ),
            )
            replaced += 1

    if replaced == 0:
        raise ValueError(f"Found FP8 keys in {mdir}, but none matched nn.Linear modules on {type(model).__name__}.")

    shards = _list_safetensors_shards(mdir)
    for sp in shards:
        sd = load_file(str(sp), device=dev_str)
        clean_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k in scale_key_map:
                target_k = scale_key_map[k]
                t = v.to(dtype=compute_dtype)
                if t.ndim == 1:
                    t = t.unsqueeze(-1)
                clean_sd[target_k] = t
            elif k.endswith(".weight") and v.dtype == torch.float8_e4m3fn:
                clean_sd[k] = v
            else:
                clean_sd[k] = v.to(dtype=compute_dtype) if v.is_floating_point() else v
        model.load_state_dict(clean_sd, strict=False, assign=True)
        del sd, clean_sd

    # Re-initialize non-persistent rotary embeddings (created on meta) cleanly across transformers 4.x & 5.x
    inner = getattr(model, "model", model)
    if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None:
        rot_cls = type(inner.rotary_emb)
        try:
            inner.rotary_emb = rot_cls(config=t_cfg).to(dev)
        except TypeError:
            inner.rotary_emb = rot_cls(config=t_cfg, device=dev)

    # Handle tied lm_head/embed_tokens if checkpoint omitted lm_head.weight
    if getattr(t_cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        out_emb = model.get_output_embeddings()
        if out_emb is not None and hasattr(out_emb, "weight") and out_emb.weight.device.type == "meta":
            model.tie_weights()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta_left = [
        n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Remaining meta tensors after zero-OOM FP8 load: {meta_left[:10]}")

    return model


def _feature_cache_key(
    target_model_path: str,
    base_draft_path: str,
    train_jsonl: Path,
    replay_jsonl: Path | None,
    max_seq_len: int,
    target_topk: int,
    max_samples: int | None,
    enable_vocab_remap: bool = True,
    max_remap_tokens: int = 2048,
    min_oov_freq: int = 2,
    norm_match_lm_head: bool = True,
) -> str:
    h = hashlib.sha256()
    h.update(
        f"{target_model_path}|{base_draft_path}|{max_seq_len}|{target_topk}|{max_samples}|"
        f"remap={enable_vocab_remap}:{max_remap_tokens}:{min_oov_freq}:{norm_match_lm_head}".encode("utf-8")
    )
    h.update(train_jsonl.read_bytes())
    if replay_jsonl is not None and replay_jsonl.exists():
        h.update(replay_jsonl.read_bytes())
    return h.hexdigest()[:20]


def run_online_eagle3_adaptation(
    *,
    target_model_path: str,
    base_draft_path: str,
    train_jsonl: str | Path,
    out_dir: str | Path,
    config: OnlineAdaptConfig | None = None,
    replay_jsonl: str | Path | None = None,
    max_samples: int | None = None,
    dtype: str = "bfloat16",
    device: str | None = None,
    progress_cb: Callable[[EpochMetrics], None] | None = None,
) -> AdaptRunReport:
    """Full GPU/CPU pipeline: load frozen target + base EAGLE-3, optional vocab remap, tap features, adapt & export."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = config or OnlineAdaptConfig()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch_dtype = resolve_torch_dtype(dtype)
    if dev.type == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    train_p = Path(train_jsonl)
    replay_p = Path(replay_jsonl) if replay_jsonl is not None else None

    draft_model, layout = load_eagle3_checkpoint(base_draft_path, device=dev, dtype=torch_dtype)
    vocab_remap_dict: dict[str, Any] | None = None

    cache_file: Path | None = None
    samples: list[PreparedSample] | None = None
    embed_tokens: nn.Embedding | None = None
    if cfg.cache_features_dir:
        cdir = Path(cfg.cache_features_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        ckey = _feature_cache_key(
            target_model_path,
            base_draft_path,
            train_p,
            replay_p,
            cfg.max_seq_len,
            cfg.target_topk,
            max_samples,
            enable_vocab_remap=cfg.enable_vocab_remap,
            max_remap_tokens=cfg.max_remap_tokens,
            min_oov_freq=cfg.min_oov_freq,
            norm_match_lm_head=cfg.norm_match_lm_head,
        )
        cache_file = cdir / f"eagle3_features_{ckey}.pt"
        if cache_file.exists():
            cached = torch.load(str(cache_file), map_location="cpu", weights_only=False)
            if isinstance(cached, dict) and cached.get("samples") and "embed_weight" in cached:
                samples = cached["samples"]
                ew = cached["embed_weight"].to(device=dev, dtype=torch_dtype)
                embed_tokens = nn.Embedding.from_pretrained(ew, freeze=True)
                if cfg.enable_vocab_remap and "remapped_d2t" in cached:
                    draft_model.d2t.data.copy_(cached["remapped_d2t"].to(device=dev, dtype=torch.long))
                    draft_model.t2d.data.copy_(cached["remapped_t2d"].to(device=dev, dtype=torch.bool))
                    draft_model.lm_head.weight.data.copy_(
                        cached["remapped_lm_head"].to(device=dev, dtype=draft_model.lm_head.weight.dtype)
                    )
                    vocab_remap_dict = cached.get("vocab_remap_report")

    if samples is None or embed_tokens is None:
        from transformers import AutoConfig

        tokenizer = AutoTokenizer.from_pretrained(target_model_path, trust_remote_code=True)
        t_cfg = AutoConfig.from_pretrained(target_model_path, trust_remote_code=True)
        target_model: nn.Module | None = None
        if dev.type == "cuda":
            # Auto-detect FP8 safetensors checkpoints (e.g. Llama-3.3-70B-Instruct-FP8) and load
            # directly in native float8_e4m3fn (~1 byte/param) to prevent 141 GB BF16 decompression OOM.
            local_target_dir = Path(target_model_path)
            if not local_target_dir.is_dir() and getattr(t_cfg, "quantization_config", None) is not None:
                try:
                    from huggingface_hub import snapshot_download

                    local_target_dir = Path(snapshot_download(str(target_model_path)))
                except Exception:
                    local_target_dir = Path(target_model_path)
            fp8_mods, _ = inspect_fp8_safetensors_layers(local_target_dir)
            if fp8_mods:
                target_model = load_fp8_causal_lm_zero_oom(
                    local_target_dir,
                    device=dev,
                    compute_dtype=torch_dtype,
                )

        if target_model is None:
            if getattr(t_cfg, "quantization_config", None) is not None and dev.type == "cuda":
                target_model = AutoModelForCausalLM.from_pretrained(
                    target_model_path,
                    dtype="auto",
                    device_map={"": dev},
                    trust_remote_code=True,
                )
            else:
                target_model = AutoModelForCausalLM.from_pretrained(
                    target_model_path,
                    dtype=torch_dtype,
                    trust_remote_code=True,
                ).to(dev)
        target_model.eval()
        if draft_model.embed_tokens is not None:
            # Draft models with hidden_size != target_hidden_size (e.g. EAGLE3-LLaMA3.3-70B: 6144 vs 8192)
            # carry their own embed_tokens matching draft hidden_size; never substitute target embeddings.
            embed_tokens = nn.Embedding.from_pretrained(
                draft_model.embed_tokens.weight.detach().clone().to(device=dev, dtype=torch_dtype),
                freeze=True,
            )
        else:
            embed_tokens = copy.deepcopy(target_model.get_input_embeddings()).to(dev)

        train_recs = load_traffic_jsonl(train_p)
        if max_samples is not None:
            train_recs = train_recs[:max_samples]

        train_toks: list[tuple[torch.Tensor, torch.Tensor]] = []
        for rec in train_recs:
            tok = tokenize_traffic_record(
                rec, tokenizer, max_seq_len=cfg.max_seq_len, enable_thinking=cfg.enable_thinking
            )
            if tok is not None:
                train_toks.append(tok)

        replay_toks: list[tuple[torch.Tensor, torch.Tensor]] = []
        if replay_p is not None and replay_p.exists() and cfg.replay_ratio > 0.0 and train_toks:
            replay_recs = load_traffic_jsonl(replay_p)
            n_replay = max(1, int(round(len(train_toks) * cfg.replay_ratio)))
            for rec in replay_recs[:n_replay]:
                tok = tokenize_traffic_record(
                    rec, tokenizer, max_seq_len=cfg.max_seq_len, enable_thinking=cfg.enable_thinking
                )
                if tok is not None:
                    replay_toks.append(tok)

        if cfg.enable_vocab_remap and train_toks:
            out_emb = target_model.get_output_embeddings()
            if out_emb is None or not hasattr(out_emb, "weight"):
                raise AttributeError("Target model does not expose `get_output_embeddings().weight` for vocab remap.")
            special_ids = [
                tid
                for tid in (
                    getattr(tokenizer, "bos_token_id", None),
                    getattr(tokenizer, "eos_token_id", None),
                    getattr(tokenizer, "pad_token_id", None),
                    *(getattr(tokenizer, "all_special_ids", []) or []),
                )
                if isinstance(tid, int)
            ]
            remap_rep: VocabRemapReport = remap_eagle3_draft_vocab(
                draft_model=draft_model,
                target_lm_head_weight=out_emb.weight,
                train_token_seqs=train_toks,
                replay_token_seqs=replay_toks,
                max_remap_tokens=cfg.max_remap_tokens,
                min_oov_freq=cfg.min_oov_freq,
                protected_token_ids=special_ids,
                norm_match_lm_head=cfg.norm_match_lm_head,
            )
            vocab_remap_dict = remap_rep.to_dict()

        target_to_draft_idx = draft_model.build_target_to_draft_index()
        num_layers = int(target_model.config.num_hidden_layers)
        decoder_ids, _ = resolve_aux_hidden_state_layer_ids(draft_model.config, num_layers)
        tap = FrozenTargetTap(
            target_model,
            decoder_ids,
            target_to_draft_idx,
            topk=cfg.target_topk,
            device=dev,
        )

        prepared: list[PreparedSample] = [
            tap.extract_sample(ids, mask, is_replay=False, store_dtype=torch_dtype)
            for ids, mask in train_toks
        ]
        for ids, mask in replay_toks:
            prepared.append(tap.extract_sample(ids, mask, is_replay=True, store_dtype=torch_dtype))

        samples = prepared
        if cache_file is not None and samples:
            payload: dict[str, Any] = {
                "samples": samples,
                "embed_weight": embed_tokens.weight.detach().cpu(),
            }
            if cfg.enable_vocab_remap:
                payload["remapped_d2t"] = draft_model.d2t.detach().cpu()
                payload["remapped_t2d"] = draft_model.t2d.detach().cpu()
                payload["remapped_lm_head"] = draft_model.lm_head.weight.detach().cpu()
                payload["vocab_remap_report"] = vocab_remap_dict
            torch.save(payload, str(cache_file))

        # Free target model VRAM before running multi-epoch draft adaptation!
        del target_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    adapter = OnlineEAGLE3Adapter(
        draft_model=draft_model,
        layout=layout,
        embed_tokens=embed_tokens,
        config=cfg,
        device=dev,
    )
    try:
        return adapter.fit_prepared(
            samples,
            out_dir=out_dir,
            progress_cb=progress_cb,
            vocab_remap_report=vocab_remap_dict,
        )
    finally:
        del adapter, draft_model, embed_tokens
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
