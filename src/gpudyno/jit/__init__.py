"""gpudyno LLM JIT Compiler package (Apache-2.0).

Traffic-Compiled Inference:
  - `proxy`:   Drop-in OpenAI-compatible reverse proxy capturing live vLLM/SGLang traffic & TTFT/TPOT.
  - `analyze`: Computes measured traffic predictability, decode regime, and deterministic VRAM fit.
  - `compile`: Builds leak-proof 80/20 splits, nested scaling-law slices, and native OnlineEAGLE3Adapter workspaces.
  - `adapt`:   Native PyTorch/CUDA `OnlineEAGLE3Adapter` (TTT KL + base-drafter KL anchor + safetensors merge).
  - `verify`:  Anti-cheat interleaved paired dyno verifier proving lossless parity + hardware-normalized speedup.
  - `signing`: Canonical SHA-256 + Ed25519 detached signatures for tamper-evident receipts.
"""

from .compiler import (
    GENERIC_EAGLE3_BASELINES,
    CompileBuildResult,
    compile_traffic_draft,
    generate_synthetic_domain_trace,
    split_traffic_leak_proof,
)
from .policy import (
    ConcurrencyPoint,
    measure_concurrency_point,
    summarize_concurrency_crossover,
)
from .proxy import (
    JITProxyState,
    UpstreamEndpoint,
    analyze_traffic_jsonl,
    analyze_traffic_records,
    create_jit_proxy_server,
    probe_upstream_health,
    redact_messages,
    redact_text,
)
from .swapper import (
    BlueGreenSwapReceipt,
    swap_state_direct,
    trigger_proxy_swap,
)
from .schema import (
    ArmMetrics,
    LosslessParityReport,
    SplitManifest,
    TrafficAnalysis,
    TrafficRecord,
    load_traffic_jsonl,
    write_traffic_jsonl,
)
from .signing import (
    attach_integrity,
    compute_canonical_sha256,
    generate_ed25519_keypair,
    verify_receipt_integrity,
)
from .verifier import (
    SpecMetricsPoller,
    bootstrap_paired_speedup_ci,
    evaluate_lossless_parity,
    extract_spec_metrics_delta,
    render_dyno_markdown,
    verify_jit_endpoints,
)

__all__ = [
    "ArmMetrics",
    "BlueGreenSwapReceipt",
    "CompileBuildResult",
    "ConcurrencyPoint",
    "GENERIC_EAGLE3_BASELINES",
    "JITProxyState",
    "LosslessParityReport",
    "SplitManifest",
    "SpecMetricsPoller",
    "TrafficAnalysis",
    "TrafficRecord",
    "UpstreamEndpoint",
    "analyze_traffic_jsonl",
    "analyze_traffic_records",
    "attach_integrity",
    "bootstrap_paired_speedup_ci",
    "compile_traffic_draft",
    "compute_canonical_sha256",
    "create_jit_proxy_server",
    "evaluate_lossless_parity",
    "extract_spec_metrics_delta",
    "generate_ed25519_keypair",
    "generate_synthetic_domain_trace",
    "load_traffic_jsonl",
    "measure_concurrency_point",
    "probe_upstream_health",
    "redact_messages",
    "redact_text",
    "render_dyno_markdown",
    "split_traffic_leak_proof",
    "summarize_concurrency_crossover",
    "swap_state_direct",
    "trigger_proxy_swap",
    "verify_jit_endpoints",
    "verify_receipt_integrity",
    "write_traffic_jsonl",
]

try:
    from .eagle3_arch import (
        CheckpointKeyLayout,
        EAGLE3_CANONICAL_15_KEYS,
        Eagle3DraftConfig,
        Eagle3DraftModel,
        ExportVerificationReport,
        LoRALinear,
        create_synthetic_eagle3_checkpoint,
        export_native_eagle3,
        inject_eagle3_lora,
        load_eagle3_checkpoint,
        merge_eagle3_lora,
        resolve_aux_hidden_state_layer_ids,
    )
    from .online_trainer import (
        AdaptRunReport,
        EpochMetrics,
        FP8ChannelLinear,
        FrozenTargetTap,
        OnlineAdaptConfig,
        OnlineEAGLE3Adapter,
        PreparedSample,
        VocabCoverageStats,
        compute_ttt_batch_loss,
        compute_vocab_coverage,
        inspect_fp8_safetensors_layers,
        load_fp8_causal_lm_zero_oom,
        run_online_eagle3_adaptation,
    )
    from .vocab_remap import (
        VocabRemapReport,
        remap_eagle3_draft_vocab,
    )

    __all__.extend(
        [
            "AdaptRunReport",
            "CheckpointKeyLayout",
            "EAGLE3_CANONICAL_15_KEYS",
            "Eagle3DraftConfig",
            "Eagle3DraftModel",
            "EpochMetrics",
            "ExportVerificationReport",
            "FP8ChannelLinear",
            "FrozenTargetTap",
            "LoRALinear",
            "OnlineAdaptConfig",
            "OnlineEAGLE3Adapter",
            "PreparedSample",
            "VocabCoverageStats",
            "VocabRemapReport",
            "compute_ttt_batch_loss",
            "compute_vocab_coverage",
            "create_synthetic_eagle3_checkpoint",
            "export_native_eagle3",
            "inject_eagle3_lora",
            "inspect_fp8_safetensors_layers",
            "load_eagle3_checkpoint",
            "load_fp8_causal_lm_zero_oom",
            "merge_eagle3_lora",
            "remap_eagle3_draft_vocab",
            "resolve_aux_hidden_state_layer_ids",
            "run_online_eagle3_adaptation",
        ]
    )
except ImportError:
    pass
