"""CPU unit tests for `eagle3_arch.py` and `online_trainer.py` ($0 GPU spend).

Verifies:
  1. Verified real HF checkpoint config parsing (`AngelSlim/Qwen3-8B_eagle3`, `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`)
     and exact SGLang/SpecForge aux target layer index resolution `(1, L//2-1, L-4)` -> HF `(2, L//2, L-3)`.
  2. Exact 15-key safetensors and `pytorch_model.bin` loading, `d2t`/`t2d` buffer preservation,
     and round-trip native export verification (`midlayer.*` and `layers.0.*` layouts, BF16 preservation).
  3. LoRA zero-init exact identity with base drafter, plus post-training merge equivalence (< 1e-5).
  4. `FrozenTargetTap` forward-hook vs `output_hidden_states=True` parity and `t2d` OOV coverage measurement.
  5. `OnlineEAGLE3Adapter` TTT multi-step unrolled KL convergence in BOTH `lora` (zero-VRAM toggle anchor)
     and `full_draft` modes with base-drafter KL anchor and variable-length padded batching.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file

from gpudyno.jit.eagle3_arch import (
    EAGLE3_CANONICAL_15_KEYS,
    Eagle3DraftConfig,
    create_synthetic_eagle3_checkpoint,
    export_native_eagle3,
    inject_eagle3_lora,
    load_eagle3_checkpoint,
    merge_eagle3_lora,
    resolve_aux_hidden_state_layer_ids,
    set_lora_enabled,
)
from gpudyno.jit.online_trainer import (
    FrozenTargetTap,
    OnlineAdaptConfig,
    OnlineEAGLE3Adapter,
    PreparedSample,
    _collate_prepared_batch,
    _unroll_ttt_logits,
    compute_ttt_batch_loss,
    compute_vocab_coverage,
)


class _TinyBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + 0.1 * torch.tanh(self.proj(x)))


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyBlock(hidden_size) for _ in range(num_layers)])


class _TinyCausalLM(nn.Module):
    """Minimal deterministic causal LM exposing `.model.layers`, `get_input_embeddings()`, and `output_hidden_states`."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64, num_layers: int = 6, seed: int = 7) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
        )
        self.model = _TinyInnerModel(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            # Realistic peaked LLM logit scale (not near-uniform random init)
            self.lm_head.weight.mul_(4.0)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        h = self.model.embed_tokens(input_ids)
        all_h = [h] if output_hidden_states else None
        for layer in self.model.layers:
            h = layer(h)
            if all_h is not None:
                all_h.append(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=tuple(all_h) if all_h is not None else None)


def test_real_hf_config_parsing_and_sglang_aux_layer_indices():
    # Exact config.json inspected from AngelSlim/Qwen3-8B_eagle3
    angelslim_qwen3_cfg = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "attention_bias": False,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "max_position_embeddings": 40960,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 1,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 151936,
        "draft_vocab_size": 32000,
    }
    cfg = Eagle3DraftConfig.from_dict(angelslim_qwen3_cfg)
    assert cfg.hidden_size == 4096
    assert cfg.head_dim == 128
    assert cfg.draft_vocab_size == 32000
    assert cfg.vocab_size == 151936
    assert cfg.fc_bias is False

    # Qwen3-8B has 36 layers -> SGLang captures [2, 18, 33] = outputs of decoder layers (1, 17, 32)
    dec_ids, hf_idx = resolve_aux_hidden_state_layer_ids(cfg, target_num_hidden_layers=36)
    assert dec_ids == (1, 17, 32)
    assert hf_idx == (2, 18, 33)

    # Llama-3.1-8B (yuhuili/EAGLE3-LLaMA3.1-Instruct-8B omits head_dim, 32 target layers)
    yuhuili_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_hidden_layers": 1,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "float16",
        "vocab_size": 128256,
        "draft_vocab_size": 32000,
    }
    cfg2 = Eagle3DraftConfig.from_dict(yuhuili_cfg)
    assert cfg2.head_dim == 128
    dec2, hf2 = resolve_aux_hidden_state_layer_ids(cfg2, target_num_hidden_layers=32)
    assert dec2 == (1, 15, 28)
    assert hf2 == (2, 16, 29)

    # Explicit eagle_config override
    explicit_cfg = Eagle3DraftConfig.from_dict(
        {**angelslim_qwen3_cfg, "eagle_config": {"eagle_aux_hidden_state_layer_ids": [2, 19, 34]}}
    )
    dec3, hf3 = resolve_aux_hidden_state_layer_ids(explicit_cfg, target_num_hidden_layers=36)
    assert dec3 == (2, 19, 34)
    assert hf3 == (3, 20, 35)


def test_checkpoint_load_pytorch_bin_and_safetensors_roundtrip_15_keys(tmp_path: Path):
    # 1. BF16 midlayer.* checkpoint (matching AngelSlim/Qwen3-8B_eagle3 exact 15 keys)
    ckpt_dir, _ = create_synthetic_eagle3_checkpoint(
        tmp_path / "base_bf16",
        dtype=torch.bfloat16,
        layer_style="midlayer",
    )
    raw = load_file(str(ckpt_dir / "model.safetensors"))
    assert set(raw.keys()) == set(EAGLE3_CANONICAL_15_KEYS)
    assert raw["d2t"].dtype == torch.int64
    assert raw["t2d"].dtype == torch.bool
    assert raw["fc.weight"].dtype == torch.bfloat16

    # Also test loading from a real pytorch_model.bin layout (like AngelSlim/Qwen3-8B_eagle3 on HF)
    bin_dir = tmp_path / "base_bin"
    bin_dir.mkdir()
    (bin_dir / "config.json").write_text((ckpt_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    torch.save(raw, str(bin_dir / "pytorch_model.bin"))

    model, layout = load_eagle3_checkpoint(bin_dir, device="cpu", dtype=torch.float32)
    assert layout.layer_style == "midlayer"
    assert layout.has_d2t and layout.has_t2d and not layout.has_embed_tokens

    # Verify hot_token_ids matches t2d bit-for-bit
    hot_from_d2t = model.hot_token_ids
    hot_from_t2d = torch.nonzero(model.t2d, as_tuple=False).squeeze(-1)
    assert torch.equal(hot_from_d2t, hot_from_t2d)

    # Export to native safetensors and verify 100% key, shape, dtype (BF16!), and d2t/t2d fidelity
    out_dir = tmp_path / "exported_bf16"
    rep = export_native_eagle3(model, out_dir, layout)
    assert rep.tensor_count == 15
    assert rep.keys_match_source is True
    assert rep.shapes_match_source is True
    assert rep.dtypes_match_source is True
    assert rep.d2t_preserved is True
    assert rep.t2d_preserved is True
    assert set(rep.exported_keys) == set(EAGLE3_CANONICAL_15_KEYS)

    exp_sd = load_file(str(out_dir / "model.safetensors"))
    assert exp_sd["fc.weight"].dtype == torch.bfloat16
    assert torch.equal(exp_sd["d2t"], raw["d2t"])
    assert torch.equal(exp_sd["t2d"], raw["t2d"])

    exp_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert exp_cfg["architectures"] == ["LlamaForCausalLMEagle3"]

    # 2. Verify layers.0.* layout is also preserved faithfully
    l0_dir, _ = create_synthetic_eagle3_checkpoint(tmp_path / "base_l0", dtype=torch.float32, layer_style="layers")
    m_l0, lay_l0 = load_eagle3_checkpoint(l0_dir, device="cpu", dtype=torch.float32)
    assert lay_l0.layer_style == "layers"
    rep_l0 = export_native_eagle3(m_l0, tmp_path / "exp_l0", lay_l0)
    assert rep_l0.keys_match_source is True
    assert "layers.0.self_attn.q_proj.weight" in rep_l0.exported_keys


def test_lora_zero_init_and_exact_merge_forward_equivalence(tmp_path: Path):
    ckpt_dir, cfg = create_synthetic_eagle3_checkpoint(
        tmp_path / "base_fp32",
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        draft_vocab_size=48,
        dtype=torch.float32,
    )
    model, layout = load_eagle3_checkpoint(ckpt_dir, device="cpu", dtype=torch.float32)
    model.eval()

    torch.manual_seed(123)
    embeds = torch.randn(2, 12, cfg.hidden_size)
    aux_h = torch.randn(2, 12, 3 * cfg.hidden_size)
    attn_mask = torch.ones(2, 12, dtype=torch.bool)

    with torch.no_grad():
        base_logits = _unroll_ttt_logits(model, embeds, aux_h, attn_mask, ttt_steps=4)

    wrapped = inject_eagle3_lora(model, rank=8, alpha=16.0, include_lm_head=True)
    assert len(wrapped) == 9  # fc + q/k/v/o + gate/up/down + lm_head

    # At step 0 (lora_B == 0), adapted output must match base output exactly
    with torch.no_grad():
        zero_init_logits = _unroll_ttt_logits(model, embeds, aux_h, attn_mask, ttt_steps=4)
    for b_l, z_l in zip(base_logits, zero_init_logits):
        assert torch.allclose(b_l, z_l, atol=1e-6, rtol=1e-6)

    # Populate non-zero LoRA weights so output clearly diverges from base
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn_like(p) * 0.05)

    # Confirm toggling LoRA off restores exact base logits (zero-VRAM KL anchor!)
    set_lora_enabled(model, False)
    with torch.no_grad():
        toggled_base = _unroll_ttt_logits(model, embeds, aux_h, attn_mask, ttt_steps=4)
    for b_l, t_l in zip(base_logits, toggled_base):
        assert torch.allclose(b_l, t_l, atol=1e-6, rtol=1e-6)
    set_lora_enabled(model, True)

    with torch.no_grad():
        unmerged_logits = _unroll_ttt_logits(model, embeds, aux_h, attn_mask, ttt_steps=4)
    # Must differ meaningfully from base
    assert (unmerged_logits[0] - base_logits[0]).abs().max().item() > 1e-2

    # Export merged native checkpoint and reload as plain Eagle3DraftModel (zero LoRA wrappers!)
    export_dir = tmp_path / "merged_export"
    exp_rep = export_native_eagle3(model, export_dir, layout, merge_lora_in_place=False)
    assert exp_rep.keys_match_source is True
    assert exp_rep.tensor_count == 15

    reloaded, _ = load_eagle3_checkpoint(export_dir, device="cpu", dtype=torch.float32)
    reloaded.eval()
    with torch.no_grad():
        merged_logits = _unroll_ttt_logits(reloaded, embeds, aux_h, attn_mask, ttt_steps=4)

    for d, (u_l, m_l) in enumerate(zip(unmerged_logits, merged_logits)):
        max_err = (u_l - m_l).abs().max().item()
        assert max_err < 1e-5, f"LoRA merge mismatch at depth {d}: max_err={max_err}"

    # Also verify in-place merge_eagle3_lora
    n_merged = merge_eagle3_lora(model)
    assert n_merged == 9
    with torch.no_grad():
        inplace_logits = _unroll_ttt_logits(model, embeds, aux_h, attn_mask, ttt_steps=4)
    for u_l, i_l in zip(unmerged_logits, inplace_logits):
        assert (u_l - i_l).abs().max().item() < 1e-5


def test_frozen_target_tap_hook_parity_and_t2d_coverage(tmp_path: Path):
    ckpt_dir, cfg = create_synthetic_eagle3_checkpoint(
        tmp_path / "ckpt",
        hidden_size=64,
        intermediate_size=128,
        vocab_size=128,
        draft_vocab_size=48,
        target_num_hidden_layers=6,
        dtype=torch.float32,
    )
    draft, _ = load_eagle3_checkpoint(ckpt_dir, device="cpu", dtype=torch.float32)
    target = _TinyCausalLM(vocab_size=128, hidden_size=64, num_layers=6)
    dec_ids, hf_idx = resolve_aux_hidden_state_layer_ids(cfg, target_num_hidden_layers=6)
    t2d_idx = draft.build_target_to_draft_index()

    tap_hooks = FrozenTargetTap(target, dec_ids, t2d_idx, topk=32, device="cpu")
    ids = torch.arange(20, dtype=torch.long)
    mask = torch.zeros(20, dtype=torch.bool)
    mask[6:19] = True

    sample_hooks = tap_hooks.extract_sample(ids, mask, store_dtype=torch.float32)

    # Compare against fallback `output_hidden_states=True` path
    tap_fallback = FrozenTargetTap(target, dec_ids, t2d_idx, topk=32, device="cpu")
    tap_fallback._layers = None
    sample_fb = tap_fallback.extract_sample(ids, mask, store_dtype=torch.float32)

    assert torch.allclose(sample_hooks.aux_hidden_states, sample_fb.aux_hidden_states, atol=1e-6)
    assert torch.equal(sample_hooks.target_draft_topk_ids, sample_fb.target_draft_topk_ids)  # type: ignore[arg-type]

    # Check t2d coverage metric is honest and bounded in [0, 1]
    cov = compute_vocab_coverage([sample_hooks])
    assert cov.supervised_tokens == 13
    assert 0.0 <= cov.t2d_token_coverage <= 1.0
    assert abs(cov.t2d_token_coverage + cov.oov_token_rate - 1.0) < 1e-5
    assert 0.0 <= cov.mean_retained_prob_mass <= 1.0


@pytest.mark.parametrize("adapt_mode", ["lora", "full_draft"])
def test_online_eagle3_adapter_ttt_loss_decreases_and_exports_cleanly(tmp_path: Path, adapt_mode: str):
    ckpt_dir, cfg = create_synthetic_eagle3_checkpoint(
        tmp_path / f"base_{adapt_mode}",
        hidden_size=48,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        draft_vocab_size=32,
        target_num_hidden_layers=6,
        dtype=torch.float32,
    )
    draft, layout = load_eagle3_checkpoint(ckpt_dir, device="cpu", dtype=torch.float32)
    target = _TinyCausalLM(vocab_size=64, hidden_size=48, num_layers=6, seed=19)
    dec_ids, _ = resolve_aux_hidden_state_layer_ids(cfg, target_num_hidden_layers=6)
    t2d_idx = draft.build_target_to_draft_index()
    tap = FrozenTargetTap(target, dec_ids, t2d_idx, topk=32, device="cpu")

    # Build a repeating structured synthetic domain (tokens drawn from hot_token_ids so t2d covers 100%)
    hot = draft.hot_token_ids.tolist()
    samples: list[PreparedSample] = []
    for i in range(12):
        # Variable lengths (14..20) to also exercise padded TTT batching
        seq_len = 14 + (i % 7)
        pattern = [hot[(i + j * 3) % len(hot)] for j in range(seq_len)]
        ids = torch.tensor(pattern, dtype=torch.long)
        mask = torch.zeros(seq_len, dtype=torch.bool)
        mask[3 : seq_len - 1] = True
        samples.append(tap.extract_sample(ids, mask, is_replay=(i >= 10), store_dtype=torch.float32))

    out_dir = tmp_path / f"adapted_{adapt_mode}"
    adapt_cfg = OnlineAdaptConfig(
        adapt_mode=adapt_mode,
        lora_rank=8,
        lora_alpha=16.0,
        lora_include_lm_head=True,
        ttt_steps=4,
        depth_decay=0.8,
        kl_anchor_weight=0.05,
        learning_rate=5e-3 if adapt_mode == "lora" else 3e-3,
        epochs=10,
        batch_size=3,
        grad_accum_steps=1,
        warmup_ratio=0.1,
        seed=42,
    )
    adapter = OnlineEAGLE3Adapter(
        draft_model=draft,
        layout=layout,
        embed_tokens=target.get_input_embeddings(),
        config=adapt_cfg,
        device="cpu",
    )
    # Measure pre-adaptation TTT KL at step 0
    full_batch = _collate_prepared_batch(samples, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        _, pre_stats = compute_ttt_batch_loss(
            draft, target.get_input_embeddings(), full_batch, ttt_steps=adapt_cfg.ttt_steps, kl_anchor_weight=0.0
        )

    report = adapter.fit_prepared(samples, out_dir=out_dir)

    assert report.status == "ADAPTED_OK"
    assert report.num_train_samples == 10
    assert report.num_replay_samples == 2
    assert report.vocab_coverage["t2d_token_coverage"] == 1.0
    assert len(report.epoch_metrics) == 10

    first_kl = report.epoch_metrics[0]["mean_ttt_kl"]
    last_kl = report.epoch_metrics[-1]["mean_ttt_kl"]
    assert last_kl < pre_stats["ttt_kl"] * 0.75, f"Expected TTT KL to drop vs step-0 ({pre_stats['ttt_kl']} -> {last_kl})"
    assert last_kl < first_kl * 0.80, f"Expected TTT KL to decrease across epochs: {first_kl} -> {last_kl}"
    # Every TTT depth should improve from step-0 to final epoch
    for d in range(adapt_cfg.ttt_steps):
        d_pre = pre_stats["depth_kl"][d]
        d_last = report.epoch_metrics[-1]["depth_kl"][d]
        assert d_last < d_pre, f"Depth {d} KL did not decrease vs step-0: {d_pre} -> {d_last}"

    # Verify exported native checkpoint & receipt
    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "adapt_receipt.json").exists()
    assert report.export_report is not None
    assert report.export_report["keys_match_source"] is True
    assert report.export_report["shapes_match_source"] is True
    assert report.export_report["dtypes_match_source"] is True
    assert report.export_report["d2t_preserved"] is True
    assert report.export_report["t2d_preserved"] is True
    assert set(report.export_report["exported_keys"]) == set(EAGLE3_CANONICAL_15_KEYS)

    # Reload exported checkpoint and verify exact forward match to adapted model (~1e-5)
    reloaded, _ = load_eagle3_checkpoint(out_dir, device="cpu", dtype=torch.float32)
    reloaded.eval()
    batch = _collate_prepared_batch(samples[:2], torch.device("cpu"), torch.float32)
    with torch.no_grad():
        embeds = target.get_input_embeddings()(batch["input_ids"])
        out_adapted = _unroll_ttt_logits(draft, embeds, batch["aux_hidden_states"], batch["attention_mask"], ttt_steps=4)
        out_reloaded = _unroll_ttt_logits(reloaded, embeds, batch["aux_hidden_states"], batch["attention_mask"], ttt_steps=4)
    for a_l, r_l in zip(out_adapted, out_reloaded):
        assert (a_l - r_l).abs().max().item() < 1e-5


def test_padded_variable_length_batch_has_no_nan_gradients(tmp_path: Path):
    ckpt_dir, cfg = create_synthetic_eagle3_checkpoint(tmp_path / "pad_ckpt", hidden_size=32, intermediate_size=64, vocab_size=64, draft_vocab_size=32, dtype=torch.float32)
    draft, _ = load_eagle3_checkpoint(ckpt_dir, device="cpu", dtype=torch.float32)
    target = _TinyCausalLM(vocab_size=64, hidden_size=32, num_layers=6)
    dec_ids, _ = resolve_aux_hidden_state_layer_ids(cfg, target_num_hidden_layers=6)
    tap = FrozenTargetTap(target, dec_ids, draft.build_target_to_draft_index(), topk=16, device="cpu")

    s_short = tap.extract_sample(torch.arange(8, dtype=torch.long), torch.tensor([0, 0, 1, 1, 1, 1, 1, 0], dtype=torch.bool), store_dtype=torch.float32)
    s_long = tap.extract_sample(torch.arange(24, dtype=torch.long) % 64, torch.ones(24, dtype=torch.bool), store_dtype=torch.float32)

    batch = _collate_prepared_batch([s_short, s_long], torch.device("cpu"), torch.float32)
    loss, stats = compute_ttt_batch_loss(draft, target.get_input_embeddings(), batch, ttt_steps=5)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in draft.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
    assert len(stats["depth_kl"]) == 5
