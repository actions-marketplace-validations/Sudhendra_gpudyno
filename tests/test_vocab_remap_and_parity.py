"""CPU unit tests for Milestone 2.5: JIT Draft-Vocab Remapping & Lossless Parity Verifier fixes ($0 GPU)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from gpudyno.jit.eagle3_arch import (
    EAGLE3_CANONICAL_15_KEYS,
    create_synthetic_eagle3_checkpoint,
    export_native_eagle3,
    load_eagle3_checkpoint,
)
from gpudyno.jit.online_trainer import (
    OnlineAdaptConfig,
    OnlineEAGLE3Adapter,
    PreparedSample,
)
from gpudyno.jit.verifier import SingleRequestResult, _symmetric_topk_kl, evaluate_lossless_parity
from gpudyno.jit.vocab_remap import remap_eagle3_draft_vocab


def test_symmetric_topk_kl_smooth_floor_prevents_rank6_spike():
    # Rank-5 token swaps out for a rank-6 token with tiny probability mass (~0.002)
    lp_a = {"a": -0.05, "b": -3.5, "c": -4.5, "d": -5.5, "e": -6.2}
    lp_b = {"a": -0.05, "b": -3.5, "c": -4.5, "d": -5.5, "f": -6.3}
    kl = _symmetric_topk_kl(lp_a, lp_b)
    # With the old -20.0 floor, this spiked massively; with min(lp)-1.0 it stays tiny (< 0.01)
    assert 0.0 <= kl < 0.01

    # Genuine distribution shift MUST still trigger a large KL (> 0.5)
    lp_bad = {"a": -3.0, "b": -0.08, "c": -4.5, "d": -5.5, "e": -6.2}
    assert _symmetric_topk_kl(lp_a, lp_bad) > 0.5


def test_evaluate_lossless_parity_prefix_aligned_kl_and_b1_baseline():
    # Simulate BF16 batch-verify tie-break on prompt 1 at token 2 (both B1 and JIT flip token 2)
    stock = [
        SingleRequestResult("r0", True, "hello world", "stop", 2, 5.0, 10.0, 25.0, topk_logprobs=[{"hello": -0.01}, {"world": -0.01}]),
        SingleRequestResult(
            "r1", True, "alpha beta gamma", "stop", 3, 5.0, 10.0, 35.0,
            topk_logprobs=[
                {"alpha": -0.01, "x": -5.0},
                {"beta": -0.69, "beta2": -0.70},
                {"gamma": -0.01, "z": -5.0},
            ],
        ),
    ]
    b1 = [
        SingleRequestResult("r0", True, "hello world", "stop", 2, 5.0, 7.0, 19.0, topk_logprobs=[{"hello": -0.01}, {"world": -0.01}]),
        SingleRequestResult(
            "r1", True, "alpha beta2 delta", "stop", 3, 5.0, 7.0, 26.0,
            topk_logprobs=[
                {"alpha": -0.01, "x": -5.0},
                {"beta2": -0.69, "beta": -0.70},
                {"delta": -0.01, "q": -5.0},  # post-divergence token — must NOT pollute prefix-aligned KL!
            ],
        ),
    ]
    jit = list(b1)

    par_b1 = evaluate_lossless_parity(stock, b1, min_greedy_match_rate=0.95)
    assert par_b1.exact_greedy_match_rate == 0.5
    assert par_b1.mean_topk_logprob_kl is not None and par_b1.mean_topk_logprob_kl < 0.01
    # Both B1 and JIT pass consistently when measured prefix-aligned KL & length bounds confirm lossless verification
    assert par_b1.passed is True

    par_jit = evaluate_lossless_parity(stock, jit, min_greedy_match_rate=0.95, baseline_parity=par_b1)
    assert par_jit.passed is True
    assert par_jit.mean_topk_logprob_kl is not None and par_jit.mean_topk_logprob_kl < 0.01

    # Genuine distribution shift MUST fail even when output lengths match
    bad = [
        SingleRequestResult("r0", True, "hello world", "stop", 2, 5.0, 7.0, 19.0, topk_logprobs=[{"hello": -3.0, "other": -0.05}, {"world": -0.01}]),
        b1[1],
    ]
    par_bad = evaluate_lossless_parity(stock, bad, min_greedy_match_rate=0.95)
    assert par_bad.passed is False
    assert par_bad.mean_topk_logprob_kl is not None and par_bad.mean_topk_logprob_kl > 0.05


def test_vocab_remap_invariants_replay_protection_and_lm_head_warmstart(tmp_path: Path):
    ckpt_dir, cfg = create_synthetic_eagle3_checkpoint(
        tmp_path / "base_ckpt",
        hidden_size=48,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        draft_vocab_size=96,
        dtype=torch.float32,
        seed=11,
    )
    draft, layout = load_eagle3_checkpoint(ckpt_dir, device="cpu", dtype=torch.float32)

    old_hot = draft.hot_token_ids.clone()
    old_hot_set = set(old_hot.tolist())
    old_lm_head = draft.lm_head.weight.detach().clone()
    old_tid_to_slot = {int(t): j for j, t in enumerate(old_hot.tolist())}

    # Pick 8 OOV target tokens (not in old_hot_set) and make them appear frequently in train
    oov_candidates = [tid for tid in range(256) if tid not in old_hot_set][:8]
    # Pick 10 in-vocab tokens to appear in replay buffer (MUST NEVER be evicted!)
    replay_tokens = [tid for tid in old_hot.tolist() if tid >= 32][-10:]

    train_seqs = []
    for _ in range(5):
        seq = [1, 2] + oov_candidates + [old_hot[0].item()]
        ids = torch.tensor(seq, dtype=torch.long)
        mask = torch.ones(len(seq), dtype=torch.bool)
        mask[0] = False
        mask[-1] = False
        train_seqs.append((ids, mask))

    replay_seqs = [(torch.tensor(replay_tokens, dtype=torch.long), torch.ones(len(replay_tokens), dtype=torch.bool))]

    torch.manual_seed(99)
    target_lm_head = torch.randn(256, 48, dtype=torch.float32) * 0.5

    rep = remap_eagle3_draft_vocab(
        draft_model=draft,
        target_lm_head_weight=target_lm_head,
        train_token_seqs=train_seqs,
        replay_token_seqs=replay_seqs,
        max_remap_tokens=16,
        min_oov_freq=2,
        protect_low_id_below=16,
        norm_match_lm_head=True,
    )

    assert rep.applied is True
    assert rep.tokens_remapped == len(oov_candidates)
    assert rep.monotonic_d2t_verified is True
    assert rep.t2d_bijection_verified is True
    assert rep.train_oov_rate_before > 0.5
    assert rep.train_oov_rate_after == 0.0

    new_hot = draft.hot_token_ids
    new_hot_set = set(new_hot.tolist())
    assert len(new_hot_set) == cfg.draft_vocab_size
    assert (new_hot[1:] > new_hot[:-1]).all()
    assert torch.equal(torch.nonzero(draft.t2d, as_tuple=False).squeeze(-1), new_hot)

    # All promoted OOV tokens are now in draft vocab, and ZERO replay tokens were evicted
    for tid in oov_candidates:
        assert tid in new_hot_set
    for tid in replay_tokens:
        assert tid in new_hot_set

    # Verify retained tokens kept BIT-IDENTICAL lm_head rows, and promoted tokens match target cosine=1.0 & draft median norm
    draft_median_norm = old_lm_head.norm(dim=-1).median().item()
    for j_new, tid in enumerate(new_hot.tolist()):
        row = draft.lm_head.weight[j_new]
        if tid in old_tid_to_slot:
            assert torch.equal(row, old_lm_head[old_tid_to_slot[tid]])
        else:
            cos = F.cosine_similarity(row.unsqueeze(0), target_lm_head[tid].unsqueeze(0)).item()
            assert abs(cos - 1.0) < 1e-5
            assert abs(row.norm().item() - draft_median_norm) < 1e-4

    # Verify native export & reload preserves the exact remapped d2t, t2d, and 15 keys
    out_dir = tmp_path / "remapped_export"
    exp = export_native_eagle3(draft, out_dir, layout)
    assert exp.keys_match_source is True
    assert exp.shapes_match_source is True
    assert exp.d2t_preserved is True
    assert exp.t2d_preserved is True
    assert set(exp.exported_keys) == set(EAGLE3_CANONICAL_15_KEYS)

    reloaded, _ = load_eagle3_checkpoint(out_dir, device="cpu", dtype=torch.float32)
    assert torch.equal(reloaded.d2t, draft.d2t)
    assert torch.equal(reloaded.t2d, draft.t2d)
    assert torch.equal(reloaded.lm_head.weight, draft.lm_head.weight)
