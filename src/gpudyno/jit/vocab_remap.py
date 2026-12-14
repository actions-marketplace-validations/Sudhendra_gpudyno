"""JIT Draft-Vocab Remapping (`d2t` / `t2d` + warm-started `lm_head` rows) for EAGLE-3.

Motivation (empirically measured on real NVIDIA L40S silicon in Milestone 2):
  Off-the-shelf EAGLE-3 checkpoints (e.g. `AngelSlim/Qwen3-8B_eagle3`, `yuhuili/EAGLE3-*`)
  compress the draft head to `draft_vocab_size = 32,000` most frequent general-corpus tokens
  via `d2t` (`int64 [32000]`) and `t2d` (`bool [V_target]`).
  On specialized production traffic, `5.69%` (Coding) to `9.28%` (JSON Tool-Use) of target
  completion tokens fall OUTSIDE `t2d` — causing guaranteed speculative rejections regardless
  of how well the draft layer is trained!

Method (zero inference overhead, 100% native SGLang & vLLM compatibility):
  1. Count supervised target token frequencies strictly on `train.jsonl` (NEVER holdout!).
  2. Protect EVERY token appearing in `train.jsonl`, `replay.jsonl` (general chat), special
     token IDs, and base ASCII/byte tokens (`tid < 256`) from eviction.
  3. Identify the top `M` hot OOV domain tokens (`freq >= min_oov_freq`, up to `max_remap_tokens`)
     and replace the `M` coldest unused draft-vocab slots (highest unused BPE IDs / lowest norms).
  4. Rebuild exact strictly-monotonic `d2t` (`hot_token_id[j] = j + d2t[j]`) and matching `t2d`
     preserving exact `draft_vocab_size = 32,000`.
  5. Preserve every retained token's exact pre-trained `lm_head` row at its new sorted index,
     and warm-start each promoted OOV token's `lm_head` row from the frozen target model's
     `lm_head.weight[tid]` (optionally norm-matched to the draft `lm_head` median row norm).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch

from .eagle3_arch import Eagle3DraftModel


@dataclass
class VocabRemapReport:
    """Audit report returned by `remap_eagle3_draft_vocab`."""

    applied: bool
    draft_vocab_size: int
    target_vocab_size: int
    tokens_remapped: int
    eligible_oov_tokens: int
    evictable_cold_pool: int
    protected_replay_tokens: int
    supervised_train_tokens: int
    train_oov_rate_before: float
    train_oov_rate_after: float
    mean_draft_lm_head_norm: float
    mean_target_lm_head_norm: float
    norm_match_applied: bool
    monotonic_d2t_verified: bool
    t2d_bijection_verified: bool
    top_promoted_token_ids: list[int] = field(default_factory=list)
    reason: str = "remapped"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def remap_eagle3_draft_vocab(
    draft_model: Eagle3DraftModel,
    target_lm_head_weight: torch.Tensor,
    train_token_seqs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    replay_token_seqs: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    *,
    max_remap_tokens: int = 2048,
    min_oov_freq: int = 2,
    protected_token_ids: Sequence[int] = (),
    protect_low_id_below: int = 256,
    norm_match_lm_head: bool = True,
) -> VocabRemapReport:
    """Remap cold unused slots in `draft_model`'s `d2t`/`t2d`/`lm_head` to hot domain OOV tokens.

    Modifies `draft_model.d2t`, `draft_model.t2d`, and `draft_model.lm_head.weight` in-place
    while keeping `draft_vocab_size` unchanged and preserving all retained pre-trained rows.
    """
    v_draft = int(draft_model.config.draft_vocab_size)
    v_target = int(draft_model.config.vocab_size)

    if v_draft >= v_target or not draft_model._has_vocab_mapping:
        return VocabRemapReport(
            applied=False,
            draft_vocab_size=v_draft,
            target_vocab_size=v_target,
            tokens_remapped=0,
            eligible_oov_tokens=0,
            evictable_cold_pool=0,
            protected_replay_tokens=0,
            supervised_train_tokens=0,
            train_oov_rate_before=0.0,
            train_oov_rate_after=0.0,
            mean_draft_lm_head_norm=0.0,
            mean_target_lm_head_norm=0.0,
            norm_match_applied=norm_match_lm_head,
            monotonic_d2t_verified=True,
            t2d_bijection_verified=True,
            reason="full_vocab_no_remap_needed",
        )

    if target_lm_head_weight.shape[0] < v_target:
        raise ValueError(
            f"target_lm_head_weight vocab {target_lm_head_weight.shape[0]} < draft config vocab_size {v_target}"
        )
    same_hidden_dim = int(target_lm_head_weight.shape[1]) == int(draft_model.config.hidden_size)

    old_hot_ids = draft_model.hot_token_ids.detach().cpu().to(torch.long)
    old_hot_list = old_hot_ids.tolist()
    if len(old_hot_list) != v_draft:
        raise ValueError(f"Expected {v_draft} hot_token_ids, got {len(old_hot_list)}")
    old_tid_to_slot: dict[int, int] = {int(tid): j for j, tid in enumerate(old_hot_list)}

    # 1. Count supervised assistant next-tokens strictly on train_token_seqs
    train_counts: Counter[int] = Counter()
    total_supervised = 0
    for ids, mask in train_token_seqs:
        ids_l = ids.detach().cpu().tolist()
        mask_l = mask.detach().cpu().tolist()
        seq_len = min(len(ids_l), len(mask_l))
        for pos in range(seq_len - 1):
            if mask_l[pos]:
                nxt = int(ids_l[pos + 1])
                if 0 <= nxt < v_target:
                    train_counts[nxt] += 1
                    total_supervised += 1

    if total_supervised == 0:
        return VocabRemapReport(
            applied=False,
            draft_vocab_size=v_draft,
            target_vocab_size=v_target,
            tokens_remapped=0,
            eligible_oov_tokens=0,
            evictable_cold_pool=0,
            protected_replay_tokens=0,
            supervised_train_tokens=0,
            train_oov_rate_before=0.0,
            train_oov_rate_after=0.0,
            mean_draft_lm_head_norm=0.0,
            mean_target_lm_head_norm=0.0,
            norm_match_applied=norm_match_lm_head,
            monotonic_d2t_verified=True,
            t2d_bijection_verified=True,
            reason="no_supervised_train_tokens",
        )

    oov_before_toks = sum(cnt for tid, cnt in train_counts.items() if tid not in old_tid_to_slot)
    oov_rate_before = oov_before_toks / total_supervised

    # 2. Protect ALL replay tokens + special tokens + low-ID base tokens
    replay_protected: set[int] = set()
    for ids, _mask in replay_token_seqs:
        for tid in ids.detach().cpu().tolist():
            if 0 <= int(tid) < v_target:
                replay_protected.add(int(tid))

    special_protected: set[int] = {int(t) for t in protected_token_ids if t is not None and 0 <= int(t) < v_target}
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = draft_model.config.raw_config.get(k)
        if isinstance(val, int) and 0 <= val < v_target:
            special_protected.add(val)

    # 3. Rank hot OOV domain tokens by frequency descending (tie-break by lower tid)
    eligible_oov = [
        tid
        for tid, cnt in train_counts.items()
        if (tid not in old_tid_to_slot) and (cnt >= min_oov_freq)
    ]
    eligible_oov.sort(key=lambda tid: (-train_counts[tid], tid))

    # 4. Find evictable cold unused draft slots:
    #    NEVER evict any token seen in train, seen in replay, special, or < protect_low_id_below.
    old_w_cpu = draft_model.lm_head.weight.detach().cpu()
    old_row_norms = old_w_cpu.to(torch.float32).norm(dim=-1).tolist()

    evictable_cold: list[int] = [
        tid
        for tid in old_hot_list
        if (train_counts[tid] == 0)
        and (tid not in replay_protected)
        and (tid not in special_protected)
        and (tid >= protect_low_id_below)
    ]
    # Deterministically evict highest-ID rarest unused BPE merges first (tie-break by smaller row norm)
    evictable_cold.sort(key=lambda tid: (-tid, old_row_norms[old_tid_to_slot[tid]]))

    num_remap = min(int(max_remap_tokens), len(eligible_oov), len(evictable_cold))
    draft_median_norm = float(old_w_cpu.to(torch.float32).norm(dim=-1).median().item())

    if num_remap <= 0:
        return VocabRemapReport(
            applied=False,
            draft_vocab_size=v_draft,
            target_vocab_size=v_target,
            tokens_remapped=0,
            eligible_oov_tokens=len(eligible_oov),
            evictable_cold_pool=len(evictable_cold),
            protected_replay_tokens=len(replay_protected),
            supervised_train_tokens=total_supervised,
            train_oov_rate_before=round(oov_rate_before, 6),
            train_oov_rate_after=round(oov_rate_before, 6),
            mean_draft_lm_head_norm=round(draft_median_norm, 6),
            mean_target_lm_head_norm=0.0,
            norm_match_applied=norm_match_lm_head,
            monotonic_d2t_verified=True,
            t2d_bijection_verified=True,
            reason="no_eligible_oov_or_evictable_slots",
        )

    promoted = eligible_oov[:num_remap]
    evicted_set = set(evictable_cold[:num_remap])
    retained_set = set(old_hot_list) - evicted_set
    new_hot_list = sorted(retained_set | set(promoted))
    if len(new_hot_list) != v_draft:
        raise RuntimeError(f"Remapped vocab size invariant broken: {len(new_hot_list)} != {v_draft}")

    new_hot_ids = torch.tensor(new_hot_list, dtype=torch.long)
    monotonic_ok = bool((new_hot_ids[1:] > new_hot_ids[:-1]).all().item())
    if not monotonic_ok:
        raise RuntimeError("Remapped hot_token_ids are not strictly monotonic ascending.")

    new_d2t = (new_hot_ids - torch.arange(v_draft, dtype=torch.long)).to(torch.long)
    new_t2d = torch.zeros(v_target, dtype=torch.bool)
    new_t2d[new_hot_ids] = True
    bijection_ok = bool(
        torch.equal(new_d2t + torch.arange(v_draft, dtype=torch.long), new_hot_ids)
        and torch.equal(torch.nonzero(new_t2d, as_tuple=False).squeeze(-1), new_hot_ids)
    )
    if not bijection_ok:
        raise RuntimeError("Remapped d2t/t2d bijection invariant failed.")

    # 5. Rebuild lm_head.weight preserving retained rows bit-for-bit and warm-starting promoted rows from target.
    #    When draft_hidden != target_hidden (e.g. EAGLE3-LLaMA3.3-70B: 6144 vs 8192), fit a Ridge linear
    #    projection W_proj: R^{H_target} -> R^{H_draft} across all existing shared vocab rows first.
    tgt_w_cpu = target_lm_head_weight.detach().cpu()
    promoted_t = torch.tensor(promoted, dtype=torch.long)
    if same_hidden_dim:
        promoted_vecs = tgt_w_cpu[promoted_t].to(torch.float32)
    else:
        proj_dev = draft_model.lm_head.weight.device
        t_shared = tgt_w_cpu[old_hot_ids].to(device=proj_dev, dtype=torch.float32)
        d_shared = old_w_cpu.to(device=proj_dev, dtype=torch.float32)
        h_tgt = int(t_shared.shape[1])
        gram = t_shared.T @ t_shared
        ridge = max(1e-3, float(gram.diagonal().mean().item()) * 1e-2)
        gram.diagonal().add_(ridge)
        rhs = t_shared.T @ d_shared
        w_proj = torch.linalg.solve(gram, rhs)  # [H_target, H_draft]
        promoted_vecs = (tgt_w_cpu[promoted_t].to(device=proj_dev, dtype=torch.float32) @ w_proj).cpu()
        del t_shared, d_shared, gram, rhs, w_proj

    mean_tgt_norm = float(promoted_vecs.norm(dim=-1).mean().item())
    promoted_vec_map = {int(tid): promoted_vecs[idx] for idx, tid in enumerate(promoted)}

    new_w_cpu = torch.empty_like(old_w_cpu)
    for j_new, tid in enumerate(new_hot_list):
        if tid in old_tid_to_slot:
            new_w_cpu[j_new].copy_(old_w_cpu[old_tid_to_slot[tid]])
        else:
            row_f = promoted_vec_map[int(tid)]
            if norm_match_lm_head:
                rn = float(row_f.norm().item())
                if rn > 1e-8 and draft_median_norm > 1e-8:
                    row_f = row_f * (draft_median_norm / rn)
            new_w_cpu[j_new].copy_(row_f.to(old_w_cpu.dtype))

    # 6. Install in-place preserving exact devices & dtypes
    lm_device = draft_model.lm_head.weight.device
    lm_dtype = draft_model.lm_head.weight.dtype
    draft_model.lm_head.weight.data.copy_(new_w_cpu.to(device=lm_device, dtype=lm_dtype))
    draft_model.d2t.data.copy_(new_d2t.to(device=draft_model.d2t.device, dtype=torch.long))
    draft_model.t2d.data.copy_(new_t2d.to(device=draft_model.t2d.device, dtype=torch.bool))

    new_hot_set = set(new_hot_list)
    oov_after_toks = sum(cnt for tid, cnt in train_counts.items() if tid not in new_hot_set)
    oov_rate_after = oov_after_toks / total_supervised

    return VocabRemapReport(
        applied=True,
        draft_vocab_size=v_draft,
        target_vocab_size=v_target,
        tokens_remapped=num_remap,
        eligible_oov_tokens=len(eligible_oov),
        evictable_cold_pool=len(evictable_cold),
        protected_replay_tokens=len(replay_protected),
        supervised_train_tokens=total_supervised,
        train_oov_rate_before=round(oov_rate_before, 6),
        train_oov_rate_after=round(oov_rate_after, 6),
        mean_draft_lm_head_norm=round(draft_median_norm, 6),
        mean_target_lm_head_norm=round(mean_tgt_norm, 6),
        norm_match_applied=norm_match_lm_head,
        monotonic_d2t_verified=monotonic_ok,
        t2d_bijection_verified=bijection_ok,
        top_promoted_token_ids=promoted[:32],
        reason="remapped",
    )
